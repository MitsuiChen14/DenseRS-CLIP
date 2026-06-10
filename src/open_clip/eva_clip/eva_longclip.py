import os
import torch
import logging
from typing import Union
from torch import nn
from typing import Optional, Tuple, Union, Dict, Any
from .model import CLIP, CustomCLIP, get_cast_dtype
from .factory import create_model, get_model_config, load_checkpoint, list_models, load_pretrained_checkpoint
from .openai import load_openai_model
from .pretrained import get_pretrained_cfg, download_pretrained, list_pretrained_tags_by_model
from open_clip.transform import image_transform, det_image_transform
from .constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

def set_kps_moddel(model):
    positional_embedding_pre = model.text.positional_embedding.type(model.dtype)
    length, dim = positional_embedding_pre.shape
    keep_len = 20
    positional_embedding_new = torch.zeros([4*length-3*keep_len, dim], dtype=model.dtype)
    for i in range(keep_len):
        positional_embedding_new[i] = positional_embedding_pre[i]
    for i in range(length-1-keep_len):
        positional_embedding_new[4*i + keep_len] = positional_embedding_pre[i + keep_len]
        positional_embedding_new[4*i + 1 + keep_len] = 3*positional_embedding_pre[i + keep_len]/4 + 1*positional_embedding_pre[i+1+keep_len]/4
        positional_embedding_new[4*i + 2+keep_len] = 2*positional_embedding_pre[i+keep_len]/4 + 2*positional_embedding_pre[i+1+keep_len]/4
        positional_embedding_new[4*i + 3+keep_len] = 1*positional_embedding_pre[i+keep_len]/4 + 3*positional_embedding_pre[i+1+keep_len]/4
    positional_embedding_new[4*length -3*keep_len - 4] = positional_embedding_pre[length-1] + 0*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    positional_embedding_new[4*length -3*keep_len - 3] = positional_embedding_pre[length-1] + 1*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    positional_embedding_new[4*length -3*keep_len - 2] = positional_embedding_pre[length-1] + 2*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    positional_embedding_new[4*length -3*keep_len - 1] = positional_embedding_pre[length-1] + 3*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    positional_embedding_res = positional_embedding_new.clone()
    model.text.positional_embedding = nn.Parameter(positional_embedding_new, requires_grad=False)
    model.text.positional_embedding_res = nn.Parameter(positional_embedding_res, requires_grad=True)
    
    return model

def load_state_dict(model_name, model, checkpoint_path):
    checkpoint_path = checkpoint_path
    logging.info(f'Loading pretrained {model_name} weights ({checkpoint_path}).')
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    else:
        state_dict = state_dict 
    model.load_state_dict(state_dict)
    print(f'Loading pretrained {model_name} weights ({checkpoint_path}).')
    return model
    
    
def create_model(
        model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_patch_dropout: Optional[float] = None,
        checkpoint_path: str = '',
        load_from_clip: bool = True,
):
    model_name = model_name.replace('/', '-')  # for callers using old naming with / in ViT names
    if isinstance(device, str):
        device = torch.device(device)
    model_cfg = get_model_config(model_name)
    if model_cfg is not None:
        logging.info(f'Loaded {model_name} model config.')
    else:
        logging.error(f'Model config for {model_name} not found; available models {list_models()}.')
        raise RuntimeError(f'Model config for {model_name} not found.')
    if 'rope' in model_cfg.get('vision_cfg', {}):
        if model_cfg['vision_cfg']['rope']:
            os.environ['RoPE'] = "1"
    else:
        os.environ['RoPE'] = "0"
    if force_quick_gelu:
        # override for use of QuickGELU on non-OpenAI transformer models
        model_cfg["quick_gelu"] = True
    if force_patch_dropout is not None:
        # override the default patch dropout value
        model_cfg['vision_cfg']["patch_dropout"] = force_patch_dropout

    cast_dtype = get_cast_dtype(precision)
    model_cfg['text_cfg']['use_kps'] = True
    model = CustomCLIP(**model_cfg, cast_dtype=cast_dtype)
    
    if load_from_clip:
        model = load_state_dict(model_name, model, checkpoint_path)
        model.text.context_length = 248
        model.text.register_buffer('attn_mask', model.text.build_attention_mask(), persistent=False)
        model = set_kps_moddel(model)
    else:
        positional_embedding_pre = model.text.positional_embedding.type(model.dtype)
        length, dim = positional_embedding_pre.shape
        keep_len = 20
        model.text.positional_embedding = nn.Parameter(torch.empty(4*length-3*keep_len, dim))
        model.text.positional_embedding_res = nn.Parameter(torch.empty(4*length-3*keep_len, dim))
        model.text.context_length = 248
        model.text.register_buffer('attn_mask', model.text.build_attention_mask(), persistent=False)
        model = load_state_dict(model_name, model, checkpoint_path)
        
    if "fp16" in precision or "bf16" in precision:
        logging.info(f'convert precision to {precision}')
        model = model.to(torch.bfloat16) if 'bf16' in precision else model.to(torch.float16)

    model.to(device=device)
    if jit:
        model = torch.jit.script(model)
    
    print(f'Freeze text encoder parameters', flush=True)
    for param in model.text.parameters():
        param.requires_grad = False

    return model

def create_transforms(
        image_mean: Optional[Tuple[float, ...]] = None,
        image_std: Optional[Tuple[float, ...]] = None,
        det_image_size=1024,
        image_crop_size=None,
        args=None
):
    if image_mean is None or image_std is None:
        image_mean=OPENAI_DATASET_MEAN
        image_std=OPENAI_DATASET_STD
    if image_crop_size is None:
        image_crop_size=(224,224)
    # if args.image_crop_size>0:
    #     image_crop_size=args.image_crop_size

    preprocess_train_det = det_image_transform(det_image_size,
                                                is_train=False,
                                                mean=image_mean,
                                                std=image_std,)
    
    preprocess_train_img = image_transform(image_crop_size,
                                            is_train=False,
                                            mean=image_mean,
                                            std=image_std,
                                            resize_longest_max=True,)
    preprocess_train = [preprocess_train_det, preprocess_train_img]

    preprocess_val_det = det_image_transform(det_image_size,
                                            is_train=False,
                                            mean=image_mean,
                                            std=image_std,)
    preprocess_val_img = image_transform(image_crop_size,
                                        is_train=False,
                                        mean=image_mean,
                                        std=image_std,
                                        resize_longest_max=True,
                                    )
    preprocess_val = [preprocess_val_det, preprocess_val_img]

    return preprocess_train, preprocess_val


def load_from_evaclip(
        model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_clip: bool = False,
        force_patch_dropout: Optional[float] = None,
        pretrained_image: str = '',
        pretrained_text: str = '',
        pretrained_hf: bool = True,
        pretrained_visual_model: str = None,
        pretrained_text_model: str = None,
        cache_dir: Optional[str] = None,
        load_from_clip: bool = True,
        skip_list: list  = [],
):
    model_name = model_name.replace('/', '-')  # for callers using old naming with / in ViT names
    if isinstance(device, str):
        device = torch.device(device)

    if pretrained and pretrained.lower() == 'openai':
        logging.info(f'Loading pretrained {model_name} from OpenAI.')
        model = load_openai_model(
            model_name,
            precision=precision,
            device=device,
            jit=jit,
            cache_dir=cache_dir,
        )
    else:
        model_cfg = get_model_config(model_name)
        if model_cfg is not None:
            logging.info(f'Loaded {model_name} model config.')
        else:
            logging.error(f'Model config for {model_name} not found; available models {list_models()}.')
            raise RuntimeError(f'Model config for {model_name} not found.')
        if 'rope' in model_cfg.get('vision_cfg', {}):
            if model_cfg['vision_cfg']['rope']:
                os.environ['RoPE'] = "1"
        else:
            os.environ['RoPE'] = "0"
        if force_quick_gelu:
            # override for use of QuickGELU on non-OpenAI transformer models
            model_cfg["quick_gelu"] = True
        if force_patch_dropout is not None:
            # override the default patch dropout value
            model_cfg['vision_cfg']["patch_dropout"] = force_patch_dropout

        cast_dtype = get_cast_dtype(precision)
        model = CustomCLIP(**model_cfg, cast_dtype=cast_dtype)

        pretrained_cfg = {}
        checkpoint_path = cache_dir
        logging.info(f'Loading pretrained {model_name} weights ({pretrained}).')
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(state_dict, dict) and 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        else:
            state_dict = state_dict 
        model.load_state_dict(state_dict)
        
        positional_embedding_pre = model.text.positional_embedding.type(model.dtype)
        length, dim = positional_embedding_pre.shape
        keep_len = 20
        if load_from_clip:
            positional_embedding_new = torch.zeros([4*length-3*keep_len, dim], dtype=model.dtype)
            for i in range(keep_len):
                positional_embedding_new[i] = positional_embedding_pre[i]
            for i in range(length-1-keep_len):
                positional_embedding_new[4*i + keep_len] = positional_embedding_pre[i + keep_len]
                positional_embedding_new[4*i + 1 + keep_len] = 3*positional_embedding_pre[i + keep_len]/4 + 1*positional_embedding_pre[i+1+keep_len]/4
                positional_embedding_new[4*i + 2+keep_len] = 2*positional_embedding_pre[i+keep_len]/4 + 2*positional_embedding_pre[i+1+keep_len]/4
                positional_embedding_new[4*i + 3+keep_len] = 1*positional_embedding_pre[i+keep_len]/4 + 3*positional_embedding_pre[i+1+keep_len]/4
            positional_embedding_new[4*length -3*keep_len - 4] = positional_embedding_pre[length-1] + 0*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
            positional_embedding_new[4*length -3*keep_len - 3] = positional_embedding_pre[length-1] + 1*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
            positional_embedding_new[4*length -3*keep_len - 2] = positional_embedding_pre[length-1] + 2*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
            positional_embedding_new[4*length -3*keep_len - 1] = positional_embedding_pre[length-1] + 3*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
            positional_embedding_res = positional_embedding_new.clone()
            model.text.positional_embedding = nn.Parameter(positional_embedding_new, requires_grad=False)
            model.text.positional_embedding_res = nn.Parameter(positional_embedding_res, requires_grad=True)
        else:
            model.text.positional_embedding = nn.Parameter(torch.empty(4*length-3*keep_len, dim))
            model.text.positional_embedding_res = nn.Parameter(torch.empty(4*length-3*keep_len, dim))
        if "fp16" in precision or "bf16" in precision:
            logging.info(f'convert precision to {precision}')
            model = model.to(torch.bfloat16) if 'bf16' in precision else model.to(torch.float16)

        model.to(device=device)

        # set image / mean metadata from pretrained_cfg if available, or use default
        model.visual.image_mean = pretrained_cfg.get('mean', None) or OPENAI_DATASET_MEAN
        model.visual.image_std = pretrained_cfg.get('std', None) or OPENAI_DATASET_STD

        if jit:
            model = torch.jit.script(model)
        
        print(f'Freeze text encoder parameters 2', flush=True)
        for param in model.text.parameters():
            param.requires_grad = False

    return model
    
    from .factory import create_model
    model = create_model(model_name=model_name,
            pretrained=pretrained, 
            cache_dir=checkpoint_path,
            force_custom_clip=True,
            precision='fp32',
            device=device)
    positional_embedding_pre = model.text.positional_embedding.type(model.dtype)
    length, dim = positional_embedding_pre.shape
    keep_len = 20
    positional_embedding_new = torch.zeros([4*length-3*keep_len, dim], dtype=model.dtype)
    for i in range(keep_len):
        positional_embedding_new[i] = positional_embedding_pre[i]
    for i in range(length-1-keep_len):
        positional_embedding_new[4*i + keep_len] = positional_embedding_pre[i + keep_len]
        positional_embedding_new[4*i + 1 + keep_len] = 3*positional_embedding_pre[i + keep_len]/4 + 1*positional_embedding_pre[i+1+keep_len]/4
        positional_embedding_new[4*i + 2+keep_len] = 2*positional_embedding_pre[i+keep_len]/4 + 2*positional_embedding_pre[i+1+keep_len]/4
        positional_embedding_new[4*i + 3+keep_len] = 1*positional_embedding_pre[i+keep_len]/4 + 3*positional_embedding_pre[i+1+keep_len]/4

    positional_embedding_new[4*length -3*keep_len - 4] = positional_embedding_pre[length-1] + 0*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    positional_embedding_new[4*length -3*keep_len - 3] = positional_embedding_pre[length-1] + 1*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    positional_embedding_new[4*length -3*keep_len - 2] = positional_embedding_pre[length-1] + 2*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    positional_embedding_new[4*length -3*keep_len - 1] = positional_embedding_pre[length-1] + 3*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4

    positional_embedding_res = positional_embedding_new.clone()

    model.text.positional_embedding = nn.Parameter(positional_embedding_new, requires_grad=False)
    model.text.positional_embedding_res = nn.Parameter(positional_embedding_res, requires_grad=True)
    
    return model
