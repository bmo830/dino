# Robot Subtask Classification — DINOv3 vs ResNet-50 vs CNN

Train and evaluate three two-head image classifiers (task + subtask) on a
robot demonstration dataset, then test on real hardware images.

## Repository layout

```
.
├── dataset/                       # provided dataset (train on sim, eval on real)
│   ├── images/                    # sim/<task>/<subtask>/*.png, real/<task>/<subtask>/*.png
│   ├── metadata.csv               # has columns image_path, task_label, subtask_label, split, ...
│   └── class_mappings.json
├── dino_dataset.py                # PyTorch Dataset loader
├── train_dino_classifier.py       # DINOv3 + 2-head linear classifier
├── train_baseline_classifier.py   # ResNet-50 / simple CNN baseline (same 2-head layout)
├── requirements.txt
└── README.md
```

The dataset is split via the `split` column in `metadata.csv`:
- `train`     — 720 sim images
- `val`       — 240 sim images
- `test`      — 240 sim images
- `real_test` — 132 real hardware images (held-out, never seen during training)

## Install

```bash
pip install -r requirements.txt
```

GPU + CUDA-enabled PyTorch is recommended.

## Training

**All five configurations below use exactly the same hyperparameters** for a
fair comparison:
- 50 epochs, batch size 32
- Learning rate `1e-4`
- Same augmentation set (rotation, translation, scale, shear, perspective,
  color jitter, blur, sharpness, autocontrast)

The only thing that differs between configs is the **model** and whether the
backbone encoder is **frozen** or **unfrozen** (`--unfreeze_encoder`).

Per-epoch `real_test` accuracy is logged into `history.csv` automatically.

### 1) DINOv3 — frozen encoder
```bash
python train_dino_classifier.py \
  --data_root ./dataset --output_dir ./checkpoints/dino_frozen \
  --train_split train --val_split val --test_split test --realtest_split real_test \
  --epochs 50 --batch_size 32 --learning_rate 1e-4 \
  --augment \
  --aug_rotate_deg 15 --aug_translate_x 0.08 --aug_translate_y 0.08 \
  --aug_scale_min 0.8 --aug_scale_max 1.2 --aug_shear_deg 8 \
  --aug_perspective_p 0.5 --aug_perspective_scale 0.1 \
  --aug_brightness 0.5 --aug_contrast 0.5 --aug_saturation 0.4 --aug_hue 0.1 \
  --aug_blur_p 0.5 --aug_blur_sigma 3.0 \
  --aug_sharpness_p 0.5 --aug_sharpness_factor 2.0 \
  --aug_autocontrast_p 0.5
```

### 2) DINOv3 — unfrozen encoder (expected best)
Add `--unfreeze_encoder`.
```bash
python train_dino_classifier.py \
  --data_root ./dataset --output_dir ./checkpoints/dino_unfrozen \
  --train_split train --val_split val --test_split test --realtest_split real_test \
  --epochs 50 --batch_size 32 --learning_rate 1e-4 --unfreeze_encoder \
  --augment \
  --aug_rotate_deg 15 --aug_translate_x 0.08 --aug_translate_y 0.08 \
  --aug_scale_min 0.8 --aug_scale_max 1.2 --aug_shear_deg 8 \
  --aug_perspective_p 0.5 --aug_perspective_scale 0.1 \
  --aug_brightness 0.5 --aug_contrast 0.5 --aug_saturation 0.4 --aug_hue 0.1 \
  --aug_blur_p 0.5 --aug_blur_sigma 3.0 \
  --aug_sharpness_p 0.5 --aug_sharpness_factor 2.0 \
  --aug_autocontrast_p 0.5
```

### 3) ResNet-50 (ImageNet pretrained) — frozen encoder
```bash
python train_baseline_classifier.py --model resnet50 --weights imagenet \
  --data_root ./dataset --output_dir ./checkpoints/resnet50_frozen \
  --train_split train --val_split val --test_split test --realtest_split real_test \
  --epochs 50 --batch_size 32 --learning_rate 1e-4 \
  --augment \
  --aug_rotate_deg 15 --aug_translate_x 0.08 --aug_translate_y 0.08 \
  --aug_scale_min 0.8 --aug_scale_max 1.2 --aug_shear_deg 8 \
  --aug_perspective_p 0.5 --aug_perspective_scale 0.1 \
  --aug_brightness 0.5 --aug_contrast 0.5 --aug_saturation 0.4 --aug_hue 0.1 \
  --aug_blur_p 0.5 --aug_blur_sigma 3.0 \
  --aug_sharpness_p 0.5 --aug_sharpness_factor 2.0 \
  --aug_autocontrast_p 0.5
```

### 4) ResNet-50 (ImageNet pretrained) — unfrozen encoder
```bash
python train_baseline_classifier.py --model resnet50 --weights imagenet --unfreeze_encoder \
  --data_root ./dataset --output_dir ./checkpoints/resnet50_unfrozen \
  --train_split train --val_split val --test_split test --realtest_split real_test \
  --epochs 50 --batch_size 32 --learning_rate 1e-4 \
  --augment \
  --aug_rotate_deg 15 --aug_translate_x 0.08 --aug_translate_y 0.08 \
  --aug_scale_min 0.8 --aug_scale_max 1.2 --aug_shear_deg 8 \
  --aug_perspective_p 0.5 --aug_perspective_scale 0.1 \
  --aug_brightness 0.5 --aug_contrast 0.5 --aug_saturation 0.4 --aug_hue 0.1 \
  --aug_blur_p 0.5 --aug_blur_sigma 3.0 \
  --aug_sharpness_p 0.5 --aug_sharpness_factor 2.0 \
  --aug_autocontrast_p 0.5
```

### 5) Simple CNN trained from scratch
```bash
python train_baseline_classifier.py --model cnn --weights none \
  --data_root ./dataset --output_dir ./checkpoints/cnn \
  --train_split train --val_split val --test_split test --realtest_split real_test \
  --epochs 50 --batch_size 32 --learning_rate 1e-4 \
  --augment \
  --aug_rotate_deg 15 --aug_translate_x 0.08 --aug_translate_y 0.08 \
  --aug_scale_min 0.8 --aug_scale_max 1.2 --aug_shear_deg 8 \
  --aug_perspective_p 0.5 --aug_perspective_scale 0.1 \
  --aug_brightness 0.5 --aug_contrast 0.5 --aug_saturation 0.4 --aug_hue 0.1 \
  --aug_blur_p 0.5 --aug_blur_sigma 3.0 \
  --aug_sharpness_p 0.5 --aug_sharpness_factor 2.0 \
  --aug_autocontrast_p 0.5
```

## Evaluation only (on the held-out real images)

Best checkpoint (val-based) is at `<output_dir>/<run>/dino_two_head_best.pt`
(DINO) or `baseline_best.pt` (baselines).

```bash
# DINO
python train_dino_classifier.py --eval_only \
  --data_root ./dataset --output_dir ./checkpoints/dino_frozen \
  --train_split train --val_split val --test_split real_test \
  --realtest_split none

# Baseline
python train_baseline_classifier.py --model resnet50 --weights imagenet --eval_only \
  --data_root ./dataset --output_dir ./checkpoints/resnet50_frozen \
  --train_split train --val_split val --test_split real_test \
  --realtest_split none
```

Each run produces inside its timestamped sub-folder:
- `history.csv` — per-epoch train/val/real_test metrics
- `test_metrics.csv`, `test_predictions.csv`
- `test_confusion_*.csv/.png` (task 2×2, subtask 6×6, task+subtask 12×12)
- `dino_two_head_best.pt` / `baseline_best.pt` (val-best checkpoint)
- `dino_two_head_final.pt` / `baseline_final.pt`

## Notes

- Loss: cross-entropy on the task head plus cross-entropy on the subtask head
  (weights are configurable via `--task_loss_weight` / `--subtask_loss_weight`).
- DINOv3 model used by default:
  `facebook/dinov3-vits16-pretrain-lvd1689m` (ViT-S/16, 384-d features).
  Override with `--model_name`.
- For gated Hugging Face models, run `huggingface-cli login` first or pass
  `--hf_token <token>`.
