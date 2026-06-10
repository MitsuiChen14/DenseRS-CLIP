#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${NPROC_PER_NODE:=8}"
: "${MASTER_PORT:=29500}"
: "${OUTPUT_DIR:=${ROOT_DIR}/outputs/stage2_densers_clip}"
: "${DGTRS_CLIP_STAR_CKPT:=${ROOT_DIR}/checkpoints/DGTRS_CLIP_star.pt}"
: "${TRAIN_JSONL:=${ROOT_DIR}/data/rs_data/box_jsonl/stage2_train_boxes.jsonl}"
: "${TRAIN_IMAGE_ROOT:=${ROOT_DIR}/data/rs_data/images/train}"
: "${VAL_JSONL:=${ROOT_DIR}/data/rs_data/box_jsonl/dior_test_boxes.jsonl}"
: "${VAL_IMAGE_ROOT:=${ROOT_DIR}/data/rs_data/det/DIOR/JPEGImages}"
: "${TEXT_EMBED_PATH:=${ROOT_DIR}/metadata/dior_fmp_vit_l_p14.npy}"
: "${VFM_TYPE:=dinov3-L}"

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export DENSERS_CLIP_CKPT_DIR="${DENSERS_CLIP_CKPT_DIR:-${ROOT_DIR}/checkpoints}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" torchrun \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --master_port "${MASTER_PORT}" \
  -m training.main \
  --model EVA02-CLIP-L-14 \
  --pretrained eva \
  --cache-dir "${DGTRS_CLIP_STAR_CKPT}" \
  --dataset-type rs_proposals_distill \
  --train-data "${TRAIN_JSONL}" \
  --train-image-root "${TRAIN_IMAGE_ROOT}" \
  --rs-data true \
  --batch-size 8 \
  --epochs 15 \
  --lr 1e-4 \
  --wd 0.05 \
  --warmup 500 \
  --workers 2 \
  --save-frequency 1 \
  --name "${OUTPUT_DIR}" \
  --full-visual-finetune \
  --downsample-factor 14 \
  --det-image-size 512 \
  --alpha 1.0 \
  --mode qq_vfm_distill \
  --loss_content_weight 1.0 \
  --loss_context_weight 0.1 \
  --use_vfm "${VFM_TYPE}" \
  --skip-first-eval \
  --zeroshot-frequency 1 \
  --val-data "${VAL_JSONL}" \
  --test-type dior_det \
  --val-img-dir "${VAL_IMAGE_ROOT}" \
  --embed-path "${TEXT_EMBED_PATH}"
