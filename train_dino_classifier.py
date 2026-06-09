"""Train a frozen DINOv3 encoder with task and subtask classifier heads."""

from __future__ import annotations

import argparse
import csv
import json
import os
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any


parser = argparse.ArgumentParser(description="Train DINO two-head classifier on the generated robot dataset.")
parser.add_argument("--data_root", type=Path, default=Path(__file__).resolve().parent / "dataset_sim")
parser.add_argument("--output_dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
parser.add_argument("--model_name", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
parser.add_argument("--hf_token", type=str, default=None, help="Hugging Face token for gated models. Prefer huggingface-cli login or HF_TOKEN.")
parser.add_argument("--local_files_only", action="store_true")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--learning_rate", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--val_ratio", type=float, default=0.0, help="Fallback image-level validation split if metadata has no split column.")
parser.add_argument("--split_column", type=str, default="split")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--val_split", type=str, default="val")
parser.add_argument("--test_split", type=str, default="test")
parser.add_argument("--eval_only", action="store_true", help="Load a checkpoint and run test evaluation without training.")
parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path for --eval_only. Defaults to newest *_dino_two_head_best.pt in output_dir.")
parser.add_argument("--num_workers", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--unfreeze_encoder", action="store_true")
parser.add_argument("--task_loss_weight", type=float, default=1.0)
parser.add_argument("--subtask_loss_weight", type=float, default=1.0)
parser.add_argument("--save_json", action="store_true", help="Also write legacy history.json and test_metrics.json files.")
parser.add_argument("--realtest_split", type=str, default="real_test", help="Optional split name; if present in metadata, evaluate each epoch and log to history.csv.")
parser.add_argument("--augment", action="store_true", help="Apply train-only PIL image augmentation before DINO preprocessing.")
parser.add_argument("--aug_rotate_deg", type=float, default=10.0, help="Max random rotation in degrees when --augment is set.")
parser.add_argument("--aug_translate_x", type=float, default=0.05, help="Max horizontal shift ratio when --augment is set.")
parser.add_argument("--aug_translate_y", type=float, default=0.05, help="Max vertical shift ratio when --augment is set.")
parser.add_argument("--aug_scale_min", type=float, default=0.95, help="Min random affine scale when --augment is set.")
parser.add_argument("--aug_scale_max", type=float, default=1.05, help="Max random affine scale when --augment is set.")
parser.add_argument("--aug_shear_deg", type=float, default=0.0, help="Max random shear in degrees when --augment is set.")
parser.add_argument("--aug_brightness", type=float, default=0.15, help="ColorJitter brightness range when --augment is set.")
parser.add_argument("--aug_contrast", type=float, default=0.15, help="ColorJitter contrast range when --augment is set.")
parser.add_argument("--aug_saturation", type=float, default=0.10, help="ColorJitter saturation range when --augment is set.")
parser.add_argument("--aug_hue", type=float, default=0.02, help="ColorJitter hue range when --augment is set.")
parser.add_argument("--aug_perspective_p", type=float, default=0.0, help="Probability of random perspective warp.")
parser.add_argument("--aug_perspective_scale", type=float, default=0.03, help="Perspective distortion scale.")
parser.add_argument("--aug_blur_p", type=float, default=0.0, help="Probability of Gaussian blur.")
parser.add_argument("--aug_blur_sigma", type=float, default=1.0, help="Max Gaussian blur sigma.")
parser.add_argument("--aug_sharpness_p", type=float, default=0.0, help="Probability of random sharpness adjustment.")
parser.add_argument("--aug_sharpness_factor", type=float, default=1.5, help="Sharpness factor for random sharpness adjustment.")
parser.add_argument("--aug_autocontrast_p", type=float, default=0.0, help="Probability of random autocontrast.")
parser.add_argument("--aug_hflip_p", type=float, default=0.0, help="Probability of horizontal flip. Use carefully because it changes left/right layout.")
args = parser.parse_args()

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import AutoImageProcessor, AutoModel

from dino_dataset import make_torch_dataset


AUG_FILL = (26, 40, 56)


class DinoTwoHeadClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        num_task_classes: int,
        num_subtask_classes: int,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        self.task_head = nn.Linear(feature_dim, num_task_classes)
        self.subtask_head = nn.Linear(feature_dim, num_subtask_classes)

        if self.freeze_encoder:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context = torch.no_grad() if self.freeze_encoder else nullcontext()
        with context:
            outputs = self.encoder(pixel_values=pixel_values)
            if getattr(outputs, "pooler_output", None) is not None:
                features = outputs.pooler_output
            else:
                features = outputs.last_hidden_state[:, 0]
        return self.task_head(features), self.subtask_head(features)


def collate_with_processor(processor):
    def collate(samples):
        images = [item[0] for item in samples]
        task_ids = torch.tensor([item[1] for item in samples], dtype=torch.long)
        subtask_ids = torch.tensor([item[2] for item in samples], dtype=torch.long)
        encoded = processor(images=images, return_tensors="pt")
        return encoded["pixel_values"], task_ids, subtask_ids

    return collate


def clamp_probability(value: float, name: str) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


def make_train_transform():
    if not args.augment:
        return None

    ops = []
    scale = None
    if args.aug_scale_min != 1.0 or args.aug_scale_max != 1.0:
        if args.aug_scale_min <= 0.0 or args.aug_scale_max <= 0.0 or args.aug_scale_min > args.aug_scale_max:
            raise ValueError("--aug_scale_min/--aug_scale_max must be positive and min <= max")
        scale = (args.aug_scale_min, args.aug_scale_max)

    if any(
        [
            args.aug_rotate_deg,
            args.aug_translate_x,
            args.aug_translate_y,
            args.aug_shear_deg,
            scale is not None,
        ]
    ):
        ops.append(
            transforms.RandomAffine(
                degrees=(-args.aug_rotate_deg, args.aug_rotate_deg),
                translate=(args.aug_translate_x, args.aug_translate_y),
                scale=scale,
                shear=(-args.aug_shear_deg, args.aug_shear_deg) if args.aug_shear_deg else None,
                interpolation=InterpolationMode.BILINEAR,
                fill=AUG_FILL,
            )
        )

    if args.aug_perspective_p > 0.0:
        ops.append(
            transforms.RandomPerspective(
                distortion_scale=args.aug_perspective_scale,
                p=clamp_probability(args.aug_perspective_p, "--aug_perspective_p"),
                interpolation=InterpolationMode.BILINEAR,
                fill=AUG_FILL,
            )
        )

    if any([args.aug_brightness, args.aug_contrast, args.aug_saturation, args.aug_hue]):
        ops.append(
            transforms.ColorJitter(
                brightness=args.aug_brightness,
                contrast=args.aug_contrast,
                saturation=args.aug_saturation,
                hue=args.aug_hue,
            )
        )

    if args.aug_autocontrast_p > 0.0:
        ops.append(transforms.RandomAutocontrast(p=clamp_probability(args.aug_autocontrast_p, "--aug_autocontrast_p")))
    if args.aug_sharpness_p > 0.0:
        ops.append(
            transforms.RandomAdjustSharpness(
                sharpness_factor=args.aug_sharpness_factor,
                p=clamp_probability(args.aug_sharpness_p, "--aug_sharpness_p"),
            )
        )
    if args.aug_blur_p > 0.0:
        ops.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, args.aug_blur_sigma))],
                p=clamp_probability(args.aug_blur_p, "--aug_blur_p"),
            )
        )
    if args.aug_hflip_p > 0.0:
        ops.append(transforms.RandomHorizontalFlip(p=clamp_probability(args.aug_hflip_p, "--aug_hflip_p")))

    return transforms.Compose(ops) if ops else None


def metadata_has_split_column(data_root: Path, split_column: str) -> bool:
    metadata_csv = data_root / "metadata.csv"
    with metadata_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames is not None and split_column in reader.fieldnames


def load_dino_components():
    load_kwargs = {"local_files_only": args.local_files_only}
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        load_kwargs["token"] = hf_token

    try:
        processor = AutoImageProcessor.from_pretrained(
            args.model_name,
            **load_kwargs,
        )
        encoder = AutoModel.from_pretrained(
            args.model_name,
            **load_kwargs,
        )
    except OSError as exc:
        message = str(exc).lower()
        if "gated repo" in message or "restricted" in message:
            raise RuntimeError(
                f"Cannot load gated Hugging Face model '{args.model_name}'. "
                "Use the default public DINO model, or log in with `huggingface-cli login` "
                "after receiving access to the gated repo."
            ) from exc
        raise
    return processor, encoder


def checkpoint_args() -> dict[str, object]:
    saved_args = vars(args).copy()
    if saved_args.get("hf_token"):
        saved_args["hf_token"] = "<redacted>"
    for key, value in list(saved_args.items()):
        if isinstance(value, Path):
            saved_args[key] = str(value)
    return saved_args


def load_checkpoint(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def make_run_stamp() -> str:
    return datetime.now().strftime("%y%m%d_%H%M%S")


def resolve_eval_checkpoint_path(output_dir: Path) -> Path:
    if args.checkpoint is not None:
        return args.checkpoint

    candidates = [
        path
        for path in [
            output_dir / "dino_two_head_best.pt",
            *output_dir.glob("*_dino_two_head_best.pt"),
            *output_dir.glob("*/dino_two_head_best.pt"),
        ]
        if path.exists()
    ]
    if not candidates:
        return output_dir / "dino_two_head_best.pt"
    return max(candidates, key=lambda path: path.stat().st_mtime)


def scalar_metrics(metrics: dict[str, Any]) -> dict[str, float | int]:
    return {key: value for key, value in metrics.items() if isinstance(value, (int, float))}


def write_metrics_csv(metrics: dict[str, Any], path: Path) -> None:
    row = scalar_metrics(metrics)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def write_history_csv(history: list[dict[str, Any]], path: Path) -> None:
    metric_names = ("loss", "task_acc", "subtask_acc", "samples")
    splits = ("train", "val", "real_test")
    fieldnames = ["epoch"]
    for split in splits:
        for metric_name in metric_names:
            if any(split in record and metric_name in record[split] for record in history):
                fieldnames.append(f"{split}_{metric_name}")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in history:
            row: dict[str, Any] = {"epoch": record["epoch"]}
            for split in splits:
                split_metrics = record.get(split, {})
                for metric_name in metric_names:
                    key = f"{split}_{metric_name}"
                    if key in fieldnames:
                        row[key] = split_metrics.get(metric_name, "")
            writer.writerow(row)


def build_confusion_matrix(true_ids: list[int], pred_ids: list[int], num_classes: int) -> list[list[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for true_id, pred_id in zip(true_ids, pred_ids):
        if not 0 <= true_id < num_classes:
            raise ValueError(f"True label id {true_id} is outside 0..{num_classes - 1}")
        if not 0 <= pred_id < num_classes:
            raise ValueError(f"Predicted label id {pred_id} is outside 0..{num_classes - 1}")
        matrix[true_id][pred_id] += 1
    return matrix


def write_confusion_csv(matrix: list[list[int]], labels: list[str], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual\\predicted", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def write_confusion_png(matrix: list[list[int]], labels: list[str], title: str, path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    size = len(labels)
    figure_size = max(6.0, size * 0.72)
    fig, ax = plt.subplots(figsize=(figure_size, figure_size))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=range(size),
        yticks=range(size),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Actual",
        xlabel="Predicted",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    max_value = max((value for row in matrix for value in row), default=0)
    threshold = max_value / 2.0
    for row_idx, row in enumerate(matrix):
        for col_idx, value in enumerate(row):
            text_color = "white" if value > threshold else "black"
            ax.text(col_idx, row_idx, str(value), ha="center", va="center", color=text_color, fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def label_lookup(mappings: dict[str, Any], key: str) -> dict[int, str]:
    return {int(label_id): label for label_id, label in mappings[key].items()}


def write_confusion_outputs(metrics: dict[str, Any], mappings: dict[str, Any], output_dir: Path, prefix: str) -> dict[str, Path]:
    predictions = metrics.get("predictions")
    if not predictions:
        return {}

    task_true = predictions["task_true"]
    task_pred = predictions["task_pred"]
    subtask_true = predictions["subtask_true"]
    subtask_pred = predictions["subtask_pred"]
    task_labels_by_id = label_lookup(mappings, "id_to_task")
    subtask_labels_by_id = label_lookup(mappings, "id_to_subtask")
    ordered_task_ids = sorted(task_labels_by_id)
    ordered_subtask_ids = sorted(subtask_labels_by_id)
    task_index = {task_id: index for index, task_id in enumerate(ordered_task_ids)}
    subtask_index = {subtask_id: index for index, subtask_id in enumerate(ordered_subtask_ids)}

    combined_ids = [
        (task_id, subtask_id)
        for task_id in ordered_task_ids
        for subtask_id in ordered_subtask_ids
    ]
    combined_index = {label_pair: index for index, label_pair in enumerate(combined_ids)}

    combined_true = [combined_index[(task_id, subtask_id)] for task_id, subtask_id in zip(task_true, subtask_true)]
    combined_pred = [combined_index[(task_id, subtask_id)] for task_id, subtask_id in zip(task_pred, subtask_pred)]
    combined_labels = [
        f"{task_labels_by_id[task_id]}/{subtask_labels_by_id[subtask_id]}"
        for task_id, subtask_id in combined_ids
    ]
    subtask_true_indexed = [subtask_index[subtask_id] for subtask_id in subtask_true]
    subtask_pred_indexed = [subtask_index[subtask_id] for subtask_id in subtask_pred]
    subtask_labels = [subtask_labels_by_id[subtask_id] for subtask_id in ordered_subtask_ids]
    task_true_indexed = [task_index[task_id] for task_id in task_true]
    task_pred_indexed = [task_index[task_id] for task_id in task_pred]
    task_labels = [task_labels_by_id[task_id] for task_id in ordered_task_ids]

    outputs: dict[str, Path] = {}
    specs = [
        (
            "confusion_task_subtask_12x12",
            build_confusion_matrix(combined_true, combined_pred, len(combined_labels)),
            combined_labels,
            "Task/Subtask Confusion Matrix",
        ),
        (
            "confusion_subtask_6x6",
            build_confusion_matrix(subtask_true_indexed, subtask_pred_indexed, len(subtask_labels)),
            subtask_labels,
            "Subtask Confusion Matrix",
        ),
        (
            "confusion_task_2x2",
            build_confusion_matrix(task_true_indexed, task_pred_indexed, len(task_labels)),
            task_labels,
            "Task Confusion Matrix",
        ),
    ]

    for name, matrix, labels, title in specs:
        csv_path = output_dir / f"{prefix}_{name}.csv"
        png_path = output_dir / f"{prefix}_{name}.png"
        write_confusion_csv(matrix, labels, csv_path)
        outputs[f"{name}_csv"] = csv_path
        saved_png = write_confusion_png(matrix, labels, title, png_path)
        if saved_png is not None:
            outputs[f"{name}_png"] = saved_png

    return outputs


def write_predictions_csv(
    metrics: dict[str, Any],
    mappings: dict[str, Any],
    metadata_rows: list[dict[str, str]],
    path: Path,
) -> None:
    predictions = metrics.get("predictions")
    if not predictions:
        return

    task_true = predictions["task_true"]
    task_pred = predictions["task_pred"]
    subtask_true = predictions["subtask_true"]
    subtask_pred = predictions["subtask_pred"]
    if len(metadata_rows) != len(task_true):
        raise ValueError(f"Prediction count {len(task_true)} does not match metadata rows {len(metadata_rows)}")

    task_labels_by_id = label_lookup(mappings, "id_to_task")
    subtask_labels_by_id = label_lookup(mappings, "id_to_subtask")
    metadata_fieldnames = list(metadata_rows[0].keys()) if metadata_rows else []
    prediction_fieldnames = [
        "true_task_id",
        "true_task_label",
        "pred_task_id",
        "pred_task_label",
        "task_correct",
        "true_subtask_id",
        "true_subtask_label",
        "pred_subtask_id",
        "pred_subtask_label",
        "subtask_correct",
        "true_task_subtask_label",
        "pred_task_subtask_label",
        "task_subtask_correct",
    ]
    fieldnames = metadata_fieldnames + [
        fieldname for fieldname in prediction_fieldnames if fieldname not in metadata_fieldnames
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, true_task, pred_task, true_subtask, pred_subtask in zip(
            metadata_rows, task_true, task_pred, subtask_true, subtask_pred
        ):
            true_task_label = task_labels_by_id[true_task]
            pred_task_label = task_labels_by_id[pred_task]
            true_subtask_label = subtask_labels_by_id[true_subtask]
            pred_subtask_label = subtask_labels_by_id[pred_subtask]
            output_row = dict(row)
            output_row.update(
                {
                    "true_task_id": true_task,
                    "true_task_label": true_task_label,
                    "pred_task_id": pred_task,
                    "pred_task_label": pred_task_label,
                    "task_correct": int(true_task == pred_task),
                    "true_subtask_id": true_subtask,
                    "true_subtask_label": true_subtask_label,
                    "pred_subtask_id": pred_subtask,
                    "pred_subtask_label": pred_subtask_label,
                    "subtask_correct": int(true_subtask == pred_subtask),
                    "true_task_subtask_label": f"{true_task_label}/{true_subtask_label}",
                    "pred_task_subtask_label": f"{pred_task_label}/{pred_subtask_label}",
                    "task_subtask_correct": int(true_task == pred_task and true_subtask == pred_subtask),
                }
            )
            writer.writerow(output_row)


def loader_metadata_rows(loader) -> list[dict[str, str]] | None:
    dataset = loader.dataset
    if hasattr(dataset, "rows"):
        return list(dataset.rows)
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices") and hasattr(dataset.dataset, "rows"):
        return [dataset.dataset.rows[index] for index in dataset.indices]
    return None


def write_evaluation_outputs(
    metrics: dict[str, Any],
    mappings: dict[str, Any],
    output_dir: Path,
    prefix: str,
    metadata_rows: list[dict[str, str]] | None = None,
) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    metrics_csv_path = output_dir / f"{prefix}_metrics.csv"
    write_metrics_csv(metrics, metrics_csv_path)
    outputs["metrics_csv"] = metrics_csv_path
    outputs.update(write_confusion_outputs(metrics, mappings, output_dir, prefix))
    if metadata_rows is not None:
        predictions_csv_path = output_dir / f"{prefix}_predictions.csv"
        write_predictions_csv(metrics, mappings, metadata_rows, predictions_csv_path)
        outputs["predictions_csv"] = predictions_csv_path

    if args.save_json:
        metrics_json_path = output_dir / f"{prefix}_metrics.json"
        metrics_json_path.write_text(json.dumps(scalar_metrics(metrics), indent=2), encoding="utf-8")
        outputs["metrics_json"] = metrics_json_path

    return outputs


def run_epoch(model, loader, criterion, optimizer, device, train: bool, collect_predictions: bool = False) -> dict[str, Any]:
    model.train(train)
    if model.freeze_encoder:
        model.encoder.eval()

    total_loss = 0.0
    total = 0
    task_correct = 0
    subtask_correct = 0
    predictions = {
        "task_true": [],
        "task_pred": [],
        "subtask_true": [],
        "subtask_pred": [],
    }

    for pixel_values, task_ids, subtask_ids in loader:
        pixel_values = pixel_values.to(device)
        task_ids = task_ids.to(device)
        subtask_ids = subtask_ids.to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        task_logits, subtask_logits = model(pixel_values)
        task_loss = criterion(task_logits, task_ids)
        subtask_loss = criterion(subtask_logits, subtask_ids)
        loss = args.task_loss_weight * task_loss + args.subtask_loss_weight * subtask_loss

        if train:
            loss.backward()
            optimizer.step()

        task_pred = task_logits.argmax(dim=1)
        subtask_pred = subtask_logits.argmax(dim=1)
        batch_size = task_ids.numel()
        total += batch_size
        total_loss += float(loss.detach().cpu()) * batch_size
        task_correct += int((task_pred == task_ids).sum().detach().cpu())
        subtask_correct += int((subtask_pred == subtask_ids).sum().detach().cpu())

        if collect_predictions:
            predictions["task_true"].extend(task_ids.detach().cpu().tolist())
            predictions["task_pred"].extend(task_pred.detach().cpu().tolist())
            predictions["subtask_true"].extend(subtask_ids.detach().cpu().tolist())
            predictions["subtask_pred"].extend(subtask_pred.detach().cpu().tolist())

    metrics: dict[str, Any] = {
        "loss": total_loss / max(total, 1),
        "task_acc": task_correct / max(total, 1),
        "subtask_acc": subtask_correct / max(total, 1),
        "samples": total,
    }
    if collect_predictions:
        metrics["predictions"] = predictions
    return metrics


def make_loader(dataset: Dataset, processor, shuffle: bool, generator: torch.Generator | None = None):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=collate_with_processor(processor),
        generator=generator if shuffle else None,
    )


def make_loaders(processor):
    generator = torch.Generator().manual_seed(args.seed)
    train_transform = make_train_transform()

    if metadata_has_split_column(args.data_root, args.split_column):
        train_dataset = make_torch_dataset(
            args.data_root,
            split=args.train_split,
            split_column=args.split_column,
            transform=train_transform,
        )
        val_dataset = make_torch_dataset(args.data_root, split=args.val_split, split_column=args.split_column)
        test_dataset = make_torch_dataset(args.data_root, split=args.test_split, split_column=args.split_column)
        dataset = train_dataset
    else:
        dataset = make_torch_dataset(args.data_root, transform=train_transform)
        eval_dataset = make_torch_dataset(args.data_root)
        test_dataset = None
        if args.val_ratio <= 0.0:
            raise ValueError(
                "metadata.csv has no split column. Run prepare_dataset_splits.py first, "
                "or pass --val_ratio for the old image-level train/val fallback."
            )
        val_size = max(1, int(len(dataset) * args.val_ratio))
        train_size = len(dataset) - val_size
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        train_dataset = Subset(dataset, indices[:train_size])
        val_dataset = Subset(eval_dataset, indices[train_size:])

    train_loader = make_loader(train_dataset, processor, shuffle=True, generator=generator)
    val_loader = make_loader(val_dataset, processor, shuffle=False) if val_dataset is not None else None
    test_loader = make_loader(test_dataset, processor, shuffle=False) if test_dataset is not None else None

    realtest_loader = None
    if (
        args.realtest_split
        and args.realtest_split not in (args.train_split, args.val_split, args.test_split)
        and metadata_has_split_column(args.data_root, args.split_column)
    ):
        try:
            realtest_dataset = make_torch_dataset(
                args.data_root,
                split=args.realtest_split,
                split_column=args.split_column,
            )
            realtest_loader = make_loader(realtest_dataset, processor, shuffle=False)
        except Exception as exc:
            print(f"[WARN] could not build realtest_loader for split={args.realtest_split}: {exc}")

    split_sizes = {
        "train": len(train_dataset),
        "val": len(val_dataset) if val_dataset is not None else 0,
        "test": len(test_dataset) if test_dataset is not None else 0,
        "real_test": len(realtest_loader.dataset) if realtest_loader is not None else 0,
    }
    return dataset, train_loader, val_loader, test_loader, realtest_loader, split_sizes


def main() -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = make_run_stamp()
    run_dir = args.output_dir / run_stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    eval_checkpoint_path = resolve_eval_checkpoint_path(args.output_dir)
    eval_checkpoint = None
    if args.eval_only:
        eval_checkpoint = load_checkpoint(eval_checkpoint_path, map_location="cpu")
        args.model_name = eval_checkpoint.get("model_name", args.model_name)

    processor, encoder = load_dino_components()

    dataset, train_loader, val_loader, test_loader, realtest_loader, split_sizes = make_loaders(processor)
    mappings = dataset.class_mappings
    num_task_classes = len(mappings["task_to_id"])
    num_subtask_classes = len(mappings["subtask_to_id"])
    feature_dim = int(encoder.config.hidden_size)

    model = DinoTwoHeadClassifier(
        encoder=encoder,
        feature_dim=feature_dim,
        num_task_classes=num_task_classes,
        num_subtask_classes=num_subtask_classes,
        freeze_encoder=not args.unfreeze_encoder,
    ).to(device)

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    best_metric = -1.0
    best_path = run_dir / "dino_two_head_best.pt"

    print(
        "[DATA] "
        f"train={split_sizes['train']} val={split_sizes['val']} test={split_sizes['test']} "
        f"classes={num_task_classes} tasks/{num_subtask_classes} subtasks"
    )

    if args.eval_only:
        if test_loader is None:
            raise ValueError("--eval_only requires a test split in metadata.csv")
        model.load_state_dict(eval_checkpoint["model_state_dict"])
        with torch.no_grad():
            test_metrics = run_epoch(model, test_loader, criterion, optimizer, device, train=False, collect_predictions=True)
        eval_outputs = write_evaluation_outputs(
            test_metrics,
            mappings,
            run_dir,
            "test",
            metadata_rows=loader_metadata_rows(test_loader),
        )
        print(
            f"[TEST] loss={test_metrics['loss']:.4f} "
            f"task_acc={test_metrics['task_acc']:.4f} "
            f"subtask_acc={test_metrics['subtask_acc']:.4f}"
        )
        print(f"[DONE] Run directory: {run_dir}")
        print(f"[DONE] Loaded checkpoint: {eval_checkpoint_path}")
        print(f"[DONE] Test metrics CSV: {eval_outputs['metrics_csv']}")
        if "predictions_csv" in eval_outputs:
            print(f"[DONE] Test predictions CSV: {eval_outputs['predictions_csv']}")
        print(f"[DONE] Confusion matrices: {run_dir / 'test_confusion_*.csv'}")
        return

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        record = {"epoch": epoch, "train": train_metrics}
        message = (
            f"[Epoch {epoch:03d}] train loss={train_metrics['loss']:.4f} "
            f"task_acc={train_metrics['task_acc']:.4f} "
            f"subtask_acc={train_metrics['subtask_acc']:.4f}"
        )
        if val_loader is not None:
            with torch.no_grad():
                val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
            record["val"] = val_metrics
            metric = 0.5 * (val_metrics["task_acc"] + val_metrics["subtask_acc"])
            message += (
                f" | val loss={val_metrics['loss']:.4f} "
                f"task_acc={val_metrics['task_acc']:.4f} "
                f"subtask_acc={val_metrics['subtask_acc']:.4f}"
            )
        else:
            metric = 0.5 * (train_metrics["task_acc"] + train_metrics["subtask_acc"])

        if realtest_loader is not None:
            with torch.no_grad():
                realtest_metrics = run_epoch(model, realtest_loader, criterion, optimizer, device, train=False)
            record["real_test"] = realtest_metrics
            message += (
                f" | real_test loss={realtest_metrics['loss']:.4f} "
                f"task_acc={realtest_metrics['task_acc']:.4f} "
                f"subtask_acc={realtest_metrics['subtask_acc']:.4f}"
            )

        print(message)
        history.append(record)
        if metric > best_metric:
            best_metric = metric
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model_name,
                    "class_mappings": mappings,
                    "args": checkpoint_args(),
                    "epoch": epoch,
                    "metric": metric,
                    "split_sizes": split_sizes,
                },
                best_path,
            )

    test_metrics = None
    if test_loader is not None:
        checkpoint = load_checkpoint(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        with torch.no_grad():
            test_metrics = run_epoch(model, test_loader, criterion, optimizer, device, train=False, collect_predictions=True)
        print(
            f"[TEST] loss={test_metrics['loss']:.4f} "
            f"task_acc={test_metrics['task_acc']:.4f} "
            f"subtask_acc={test_metrics['subtask_acc']:.4f}"
        )

    final_path = run_dir / "dino_two_head_final.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": args.model_name,
            "class_mappings": mappings,
            "args": checkpoint_args(),
            "history": history,
            "split_sizes": split_sizes,
            "test_metrics": scalar_metrics(test_metrics) if test_metrics is not None else None,
        },
        final_path,
    )
    history_csv_path = run_dir / "history.csv"
    write_history_csv(history, history_csv_path)
    if args.save_json:
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if test_metrics is not None:
        eval_outputs = write_evaluation_outputs(
            test_metrics,
            mappings,
            run_dir,
            "test",
            metadata_rows=loader_metadata_rows(test_loader),
        )
    print(f"[DONE] Run directory: {run_dir}")
    print(f"[DONE] History CSV: {history_csv_path}")
    if test_metrics is not None:
        print(f"[DONE] Test metrics CSV: {run_dir / 'test_metrics.csv'}")
        if "predictions_csv" in eval_outputs:
            print(f"[DONE] Test predictions CSV: {eval_outputs['predictions_csv']}")
        print(f"[DONE] Confusion matrices: {run_dir / 'test_confusion_*.csv'}")
    print(f"[DONE] Best checkpoint: {best_path}")
    print(f"[DONE] Final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
