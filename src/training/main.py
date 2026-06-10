import glob
import logging
import os
import random
import re
import subprocess
import sys
from datetime import datetime

import numpy as np
import torch
from torch import optim
from torch.amp import GradScaler
from torch.utils.tensorboard import SummaryWriter

from open_clip import get_tokenizer
from open_clip.eva_clip import eva_longclip
from tools.k_means import run_kmeans
from tools.precompute_knns import run_knns
from tools.segmentation import run_seg
from training.data import get_data
from training.densers_clip import DenseRSCLIP
from training.distributed import broadcast_object, init_distributed_device, is_master
from training.file_utils import pt_load
from training.logger import setup_logging
from training.misc import is_main_process
from training.params import parse_args
from training.scheduler import const_lr, const_lr_cooldown, cosine_lr
from training.train import evaluate, student_teacher_ensemble, train_one_epoch
from training.utils import build_vfm, freeze_parameters


LATEST_CHECKPOINT_NAME = "epoch_latest.pt"


def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def natural_key(string_):
    """Sort checkpoint names containing epoch numbers naturally."""
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", string_.lower())]


def get_latest_checkpoint(path: str, remote: bool):
    if remote:
        result = subprocess.run(["aws", "s3", "ls", path + "/"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode == 1:
            return None
        checkpoints = [os.path.join(path, x.split(" ")[-1]) for x in result.stdout.decode().split("\n")[:-1]]
    else:
        checkpoints = glob.glob(path + "**/*.pt", recursive=True)
    if checkpoints:
        return sorted(checkpoints, key=natural_key)[-1]
    return None


def build_longclip_eva_model(args, device, trainable=True):
    """Load the DGTRS-CLIP* checkpoint used by DenseRS-CLIP."""
    model = eva_longclip.create_model(
        args.model,
        args.pretrained,
        device=device,
        precision=args.precision,
        checkpoint_path=args.cache_dir,
        load_from_clip=False,
    ).to(args.device)
    if not trainable:
        for p in model.parameters():
            p.requires_grad = False
    return model


def main(args):
    args = parse_args(args)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    device = init_distributed_device(args)

    if args.name is None:
        model_name_safe = args.model.replace("/", "-")
        date_str = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        if args.distributed:
            date_str = broadcast_object(args, date_str)
        args.name = "-".join([
            date_str,
            f"model_{model_name_safe}",
            f"lr_{args.lr}",
            f"b_{args.batch_size}",
            f"j_{args.workers}",
            f"p_{args.precision}",
        ])

    log_base_path = os.path.join(args.logs, args.name)
    writer = SummaryWriter(log_dir=log_base_path) if args.use_tensorboard else None
    args.log_path = None
    if is_master(args, local=args.log_local):
        os.makedirs(log_base_path, exist_ok=True)
        log_filename = f"out-{args.rank}" if args.log_local else "out.log"
        args.log_path = os.path.join(log_base_path, log_filename)
        if os.path.exists(args.log_path):
            print("WARNING, Experiment already exists.")

    args.log_level = logging.DEBUG if args.debug else logging.INFO
    setup_logging(args.log_path, args.log_level)
    args.checkpoint_path = os.path.join(log_base_path, "checkpoints")

    if args.precision == "fp16":
        logging.warning(
            "It is recommended to use AMP mixed-precision instead of FP16. "
            "FP16 support needs further verification and tuning, especially for train."
        )
    elif args.distributed:
        logging.info(
            f"Running in distributed mode with multiple processes. Device: {args.device}."
            f"Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}."
        )
    else:
        logging.info(f"Running with a single process. Device {args.device}.")

    if isinstance(args.force_image_size, (tuple, list)) and len(args.force_image_size) == 1:
        args.force_image_size = args.force_image_size[0]

    random_seed(args.seed, 0)
    preprocess_train, preprocess_val = eva_longclip.create_transforms(
        image_mean=args.image_mean,
        image_std=args.image_std,
        image_crop_size=(224, 224),
        det_image_size=args.det_image_size,
        args=args,
    )

    student_model = build_longclip_eva_model(args, device, trainable=True)
    random_seed(args.seed, args.rank)
    teacher_model = build_longclip_eva_model(args, device, trainable=False)

    print("text.positional_embedding.shape", student_model.text.positional_embedding.shape)
    print("text.positional_embedding_res.shape", student_model.text.positional_embedding_res.shape)

    if hasattr(student_model, "visual"):
        args.input_size = student_model.visual.image_size
    elif hasattr(student_model, "vision_model"):
        args.input_size = student_model.vision_model.image_size
    else:
        raise ValueError("student_model must have either 'visual' or 'vision_model' attribute")

    if args.lock_image:
        student_model.lock_image_tower(
            unlocked_groups=args.lock_image_unlocked_groups,
            freeze_bn_stats=args.lock_image_freeze_bn_stats,
        )
    if args.grad_checkpointing:
        student_model.set_grad_checkpointing()

    student_model = freeze_parameters(student_model, args)
    if args.full_visual_finetune and hasattr(student_model, "text"):
        for p in student_model.text.parameters():
            p.requires_grad = False

    if args.use_vfm:
        vfm_model = build_vfm(args.use_vfm).to(args.device)
    else:
        vfm_model = None

    method = DenseRSCLIP()
    student_model_without_ddp = student_model

    if is_master(args):
        logging.info("Model:")
        logging.info(f"{str(student_model)}")
        logging.info("Params:")
        params_file = os.path.join(args.logs, args.name, "params.txt")
        with open(params_file, "w") as f:
            for name in sorted(vars(args)):
                val = getattr(args, name)
                logging.info(f"  {name}: {val}")
                f.write(f"{name}: {val}\n")

    if args.distributed:
        if args.use_bn_sync:
            student_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student_model)
        ddp_args = {}
        if args.ddp_static_graph:
            ddp_args["static_graph"] = True
        student_model = torch.nn.parallel.DistributedDataParallel(student_model, device_ids=[device], **ddp_args)
        student_model_without_ddp = student_model.module

    optimizer = None
    scaler = None
    if args.rs_data:
        exclude = lambda n, p: p.ndim < 2 or "bn" in n or "ln" in n or "bias" in n or "logit_scale" in n
        include = lambda n, p: not exclude(n, p)
        named_parameters = list(student_model_without_ddp.named_parameters())
        gain_or_bias_params = [p for n, p in named_parameters if exclude(n, p) and p.requires_grad]
        rest_params = [p for n, p in named_parameters if include(n, p) and p.requires_grad]
        optimizer = optim.AdamW(
            [
                {"params": gain_or_bias_params, "weight_decay": 0.0},
                {"params": rest_params, "weight_decay": args.wd},
            ],
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )
        scaler = GradScaler("cuda") if args.precision == "amp" else None

    start_epoch = 0
    if args.resume is not None:
        checkpoint = pt_load(args.resume, map_location="cpu")
        sd = checkpoint["state_dict"]
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"]
            student_model_without_ddp.load_state_dict(sd)
            if args.dataset_type == "froster":
                teacher_model.load_state_dict(sd)
            if optimizer is not None:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if scaler is not None and "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
            if is_main_process():
                logging.info(f"=> resuming checkpoint '{args.resume}' (epoch {start_epoch})")
        else:
            student_model_without_ddp.load_state_dict(sd)
            if args.dataset_type == "froster":
                teacher_model.load_state_dict(checkpoint)
            if is_main_process():
                logging.info(f"=> loaded checkpoint '{args.resume}' (epoch {start_epoch})")

    data = get_data(args, (preprocess_train, preprocess_val), epoch=start_epoch, tokenizer=get_tokenizer(args.model))
    assert len(data), "At least one train or eval dataset must be specified."

    scheduler = None
    if "train" in data and optimizer is not None:
        total_steps = (data["train"].dataloader.num_batches // args.accum_freq) * args.epochs
        if args.lr_scheduler == "cosine":
            scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps)
        elif args.lr_scheduler == "const":
            scheduler = const_lr(optimizer, args.lr, args.warmup, total_steps)
        elif args.lr_scheduler == "const-cooldown":
            assert args.epochs_cooldown is not None, "Please specify the number of cooldown epochs for this lr schedule."
            cooldown_steps = (data["train"].dataloader.num_batches // args.accum_freq) * args.epochs_cooldown
            scheduler = const_lr_cooldown(
                optimizer,
                args.lr,
                args.warmup,
                total_steps,
                cooldown_steps,
                args.lr_cooldown_power,
                args.lr_cooldown_end,
            )
        else:
            logging.error(f"Unknown scheduler, {args.lr_scheduler}. Available options are: cosine, const, const-cooldown.")
            exit(1)

    args.save_logs = args.logs and args.logs.lower() != "none" and is_master(args)
    os.makedirs(args.checkpoint_path, exist_ok=True)

    if "train" not in data or args.eval or args.precompute_knn:
        del teacher_model
        if args.k_means:
            del vfm_model
            run_kmeans(student_model_without_ddp, data, args)
        elif args.run_seg:
            del vfm_model
            run_seg(student_model_without_ddp, data, args)
        elif args.precompute_knn:
            del student_model
            run_knns(vfm_model, data, args)
        else:
            del vfm_model
            evaluate(student_model_without_ddp, data, start_epoch, args)
        return

    if args.skip_first_eval:
        if is_main_process():
            logging.info("Evaluate before training")
        evaluate(student_model_without_ddp, data, start_epoch, args)

    for epoch in range(start_epoch, args.epochs):
        if is_master(args):
            logging.info(f"Start epoch {epoch}")
        train_one_epoch(
            student_model,
            teacher_model,
            vfm_model,
            method,
            data,
            epoch,
            optimizer,
            scaler,
            scheduler,
            writer,
            args,
        )

        completed_epoch = epoch + 1
        student_state_dict = student_model_without_ddp.state_dict()
        if args.alpha < 1.0:
            teacher_state_dict = teacher_model.state_dict()
            target_state_dict = student_teacher_ensemble(student_state_dict, teacher_state_dict, args.alpha)
        else:
            target_state_dict = student_state_dict

        if is_master(args):
            checkpoint_dict = {
                "epoch": completed_epoch,
                "name": args.name,
                "state_dict": target_state_dict,
                "optimizer": optimizer.state_dict(),
            }

            if scaler is not None:
                checkpoint_dict["scaler"] = scaler.state_dict()
            if completed_epoch == args.epochs or (
                args.save_frequency > 0 and (completed_epoch % args.save_frequency) == 0
            ):
                torch.save(checkpoint_dict, os.path.join(args.checkpoint_path, f"epoch_{completed_epoch}.pt"))
            if args.delete_previous_checkpoint:
                previous_checkpoint = os.path.join(args.checkpoint_path, f"epoch_{completed_epoch - 1}.pt")
                if os.path.exists(previous_checkpoint):
                    os.remove(previous_checkpoint)

            if args.save_most_recent:
                tmp_save_path = os.path.join(args.checkpoint_path, "tmp.pt")
                latest_save_path = os.path.join(args.checkpoint_path, LATEST_CHECKPOINT_NAME)
                torch.save(checkpoint_dict, tmp_save_path)
                os.replace(tmp_save_path, latest_save_path)

        if completed_epoch % args.zeroshot_frequency == 0:
            test_model = build_longclip_eva_model(args, device, trainable=False)
            test_model.load_state_dict(target_state_dict)
            evaluate(test_model, data, completed_epoch, args)
            del test_model

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main(sys.argv[1:])
