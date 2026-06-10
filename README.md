# 🛰️ DenseRS-CLIP

Official training code for the paper:

**DenseRS-CLIP: Enhancing Dense Feature Representation of Remote Sensing CLIP via Attention-Decoupled Dual-Branch Distillation**

DenseRS-CLIP adapts remote sensing CLIP models for dense prediction tasks such as region classification, visual grounding, and referring image segmentation. It keeps the deployed model as a standard EVA02-CLIP ViT-L/14 visual encoder, while using weak localization annotations and frozen visual teachers only during Stage-2 training.

Model weights are available on [ModelScope](https://www.modelscope.cn/models/MitsuiChen14/DenseRS-CLIP/files).

![DenseRS-CLIP framework](images/densers-clip.png)

## ✨ Overview

DenseRS-CLIP follows a two-stage training recipe.

Stage 1 obtains the domain-adapted `DGTRS-CLIP*` initialization from remote sensing image-text pre-training. Stage 2 introduces Attention-Decoupled Dual-Branch Distillation (AD2D), which improves dense patch-level representations with bounding boxes, Mask2Box regions, random grid regions, and frozen teacher models.

The Stage-2 method contains three components:

- **Structural Feature Decoupling (SFD)** separates the last visual self-attention layer into content and context branches.
- **Semantic-Aware Content Distillation (SCD)** aligns ROI features to a frozen `DGTRS-CLIP*` teacher.
- **Region Correlation Constraint (RCC)** preserves inter-region structure using VFM crop features.
- **Topology-Guided Spatial Distillation (TSD)** aligns student context self-similarity to a DINOv3 spatial teacher.

The final objective is:

```text
L_total = L_content + lambda * L_context
```

with `lambda = 0.1` in the default recipe.

## 🚀 Highlights

- Weakly localized dense CLIP adaptation without region-text annotations.
- Full visual fine-tuning of EVA02-CLIP ViT-L/14 with the text tower frozen.
- 50% ground-truth or Mask2Box regions and 50% random grid regions for ROI distillation.
- DINOv3-L/16 spatial teacher with SAT-493M normalization for topology distillation.
- No inference-time teacher, ROI crop, or extra-parameter overhead after training.

## 👀 Attention Visualization

DenseRS-CLIP improves both semantic localization and spatial topology. The content branch becomes more target-discriminative after SCD, while the context branch becomes more consistent with DINOv3's spatial attention after TSD.

![Content attention visualization](images/content-attention.png)

![Context attention visualization](images/context-attention.png)

## 🛠️ Installation

```bash
conda create -n densers-clip python=3.10
conda activate densers-clip
pip install -r requirements.txt
pip install -e .
```

The code expects CUDA-capable PyTorch. Adjust the PyTorch and xFormers versions in `requirements.txt` if your CUDA stack requires a different build.

## 📥 Checkpoints

This repository does not include datasets or model weights. Download the released checkpoints from [ModelScope](https://www.modelscope.cn/models/MitsuiChen14/DenseRS-CLIP/files), then place them under `checkpoints/`, or set `DENSERS_CLIP_CKPT_DIR` to another directory.

Expected Stage-2 checkpoint layout:

```text
DenseRS-CLIP/
└── checkpoints/
    ├── DGTRS_CLIP_star.pt
    ├── dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
    ├── dinov2_vitl14_reg4_pretrain.pth        # optional
    ├── dinov2_vitb14_reg4_pretrain.pth        # optional
    ├── sam_vit_b_01ec64.pth                   # optional
    └── sam_vit_l_0b3195.pth                   # optional
```

`DGTRS_CLIP_star.pt` is the `DGTRS-CLIP*` checkpoint used to initialize both the student and the frozen content teacher in Stage 2.

## 🗂️ Data Format

Stage-2 training consumes JSONL annotations with image names, image sizes, and bounding boxes:

```json
{"img_name": "example.tif", "image_size": [1024, 1024], "boxes_info": [{"cls": "building", "box": [10, 20, 120, 160]}]}
```

For segmentation datasets, convert each foreground mask to a minimum enclosing rectangle (Mask2Box) before writing the JSONL file. During training, each image uses half target-aligned regions and half random grid regions.

Recommended data layout:

```text
DenseRS-CLIP/
├── data/
│   └── rs_data/
│       ├── images/train/
│       ├── det/DIOR/JPEGImages/
│       └── box_jsonl/
│           ├── stage2_train_boxes.jsonl
│           └── dior_test_boxes.jsonl
└── metadata/
    └── dior_fmp_vit_l_p14.npy
```

Data, checkpoints, generated metadata, logs, and outputs are ignored by git by default.

## 🏋️ Stage-2 Training

Run the default 8-GPU recipe:

```bash
bash scripts/train_stage2_densers_clip.sh
```

Override paths without editing the script:

```bash
DGTRS_CLIP_STAR_CKPT=/path/to/DGTRS_CLIP_star.pt \
TRAIN_JSONL=/path/to/stage2_train_boxes.jsonl \
TRAIN_IMAGE_ROOT=/path/to/train/images \
VAL_JSONL=/path/to/dior_test_boxes.jsonl \
VAL_IMAGE_ROOT=/path/to/DIOR/JPEGImages \
TEXT_EMBED_PATH=/path/to/dior_fmp_vit_l_p14.npy \
DENSERS_CLIP_CKPT_DIR=/path/to/checkpoints \
bash scripts/train_stage2_densers_clip.sh
```

For a quick single-machine smoke run, reduce GPUs, batch size, and epochs:

```bash
CUDA_VISIBLE_DEVICES=0 \
NPROC_PER_NODE=1 \
OUTPUT_DIR=outputs/smoke_densers_clip \
bash scripts/train_stage2_densers_clip.sh
```

Default paper-aligned settings:

- Backbone: `DGTRS-CLIP*` with an EVA02-CLIP ViT-L/14 visual encoder.
- Input size: `512 x 512` for Stage-2 dense distillation.
- Spatial teacher: DINOv3-L/16.
- Total batch size: `64` on `8 x RTX 3090`.
- Optimizer: AdamW, `lr=1e-4`, `weight_decay=0.05`.
- Schedule: cosine decay with `500` warm-up steps.
- Training length: `15` epochs.
- Loss: `L_content + 0.1 * L_context`.

## ✅ Smoke Test

A minimal fixed-batch smoke test was run in the `clip` environment with the `DGTRS-CLIP*` checkpoint. The content distillation loss decreased from `0.1686` to `0.0102` within 12 optimization steps on a single RTX 3090, confirming that the student-teacher loss path and backward pass are functional.

Full AD2D smoke testing additionally requires the DINOv3 checkpoint:

```text
dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```

## 📁 Repository Structure

```text
DenseRS-CLIP/
├── images/                  # README figures
├── scripts/                 # training entrypoints
├── src/
│   ├── training/            # data, losses, training, evaluation hooks
│   ├── open_clip/           # CLIP/EVA-CLIP/Long-CLIP model code
│   ├── dinov3/              # local DINOv3 hub source
│   ├── dinov2/              # optional DINOv2 hub source
│   └── segment_anything/    # optional SAM teacher support
├── requirements.txt
└── setup.py
```

## 📝 Notes

- `training.main` is the canonical training entry point.
- `src/training/densers_clip.py` contains the DenseRS-CLIP loss implementation.
- Teachers and ROI crops are used only during Stage-2 training; inference keeps the original EVA02-CLIP visual encoder architecture.
- Do not commit datasets, checkpoints, generated metadata, experiment logs, or training outputs.

## 📚 Citation

```bibtex
@article{densersclip2026,
  title={DenseRS-CLIP: Enhancing Dense Feature Representation of Remote Sensing CLIP via Attention-Decoupled Dual-Branch Distillation},
  author={Deng, Yupeng and Chen, Weizhi and Chen, Jiansheng and Chen, Jingbo and Xi, Zhihao and Deng, Ligao and Meng, Yu},
  year={2026}
}
```
