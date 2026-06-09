"""Train CNN/ResNet baselines with the same two-head labels as DINO."""

from __future__ import annotations

import argparse
import csv
import json
import os
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any


parser = argparse.ArgumentParser(description="Train CNN/ResNet two-head baselines on the DINO robot dataset.")
parser.add_argument("--data_root", type=Path, default=Path(__file__).resolve().parent / "dataset_sim_real_1shot")
parser.add_argument("--output_dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "baselines")
parser.add_argument("--model", choices=["cnn", "resnet18", "resnet34", "resnet50"], default="cnn")
parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--learning_rate", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--split_column", type=str, default="split")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--val_split", type=str, default="train")
parser.add_argument("--test_split", type=str, default="real_test")
parser.add_argument("--realtest_split", type=str, default="real_test", help="Optional split for per-epoch real eval logging.")
parser.add_argument("--eval_only", action="store_true")
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--num_workers", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--unfreeze_encoder", action="store_true", help="Fine-tune pretrained ResNet encoder instead of freezing it.")
parser.add_argument("--task_loss_weight", type=float, default=1.0)
parser.add_argument("--subtask_loss_weight", type=float, default=1.0)
parser.add_argument("--augment", action="store_true", help="Apply train-only image augmentation.")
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
parser.add_argument("--aug_noise_std", type=float, default=0.0, help="Gaussian noise std on 0..1 tensor before normalization.")
parser.add_argument("--aug_erasing_p", type=float, default=0.0, help="Probability of random erasing after normalization.")
parser.add_argument("--aug_erasing_scale", type=float, default=0.04, help="Max erased area ratio for random erasing.")
args = parser.parse_args()

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from dino_dataset import make_torch_dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
AUG_FILL = (26, 40, 56)


class AddGaussianNoise:
    def __init__(self, std: float):
        self.std = std

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if self.std <= 0.0:
            return image
        return torch.clamp(image + torch.randn_like(image) * self.std, 0.0, 1.0)


class SimpleCNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (3, 32, 64, 128, 256, 512)
        blocks = []
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            blocks.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = channels[-1]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        return self.pool(features).flatten(1)


class TwoHeadImageClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        num_task_classes: int,
        num_subtask_classes: int,
        freeze_encoder: bool,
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

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context = torch.no_grad() if self.freeze_encoder else nullcontext()
        with context:
            features = self.encoder(images)
        return self.task_head(features), self.subtask_head(features)


def clamp_probability(value: float, name: str) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


def make_augmentation_ops():
    if not args.augment:
        return []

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
    return ops


def make_transform(train: bool):
    ops = [transforms.Resize((256, 448))]
    if train:
        ops.extend(make_augmentation_ops())
    ops.append(transforms.ToTensor())
    if train and args.aug_noise_std > 0.0:
        ops.append(AddGaussianNoise(args.aug_noise_std))
    ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    if train and args.aug_erasing_p > 0.0:
        ops.append(
            transforms.RandomErasing(
                p=clamp_probability(args.aug_erasing_p, "--aug_erasing_p"),
                scale=(0.01, args.aug_erasing_scale),
                ratio=(0.3, 3.3),
                value="random",
            )
        )
    return transforms.Compose(ops)


def collate(samples):
    images = torch.stack([item[0] for item in samples])
    task_ids = torch.tensor([item[1] for item in samples], dtype=torch.long)
    subtask_ids = torch.tensor([item[2] for item in samples], dtype=torch.long)
    return images, task_ids, subtask_ids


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
            output_dir / "baseline_best.pt",
            *output_dir.glob("*/baseline_best.pt"),
        ]
        if path.exists()
    ]
    if not candidates:
        return output_dir / "baseline_best.pt"
    return max(candidates, key=lambda path: path.stat().st_mtime)


def checkpoint_args() -> dict[str, object]:
    saved_args = vars(args).copy()
    for key, value in list(saved_args.items()):
        if isinstance(value, Path):
            saved_args[key] = str(value)
    return saved_args


def load_resnet_encoder(model_name: str, weights_name: str) -> tuple[nn.Module, int, str]:
    specs = {
        "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
        "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
        "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    }
    model_fn, default_weights = specs[model_name]
    weights = default_weights if weights_name == "imagenet" else None
    backbone = model_fn(weights=weights)
    feature_dim = int(backbone.fc.in_features)
    backbone.fc = nn.Identity()
    return backbone, feature_dim, "imagenet" if weights is not None else "none"


def build_model(num_task_classes: int, num_subtask_classes: int):
    if args.model == "cnn":
        encoder = SimpleCNNEncoder()
        feature_dim = encoder.feature_dim
        freeze_encoder = False
        weights_name = "none"
    else:
        encoder, feature_dim, weights_name = load_resnet_encoder(args.model, args.weights)
        freeze_encoder = not args.unfreeze_encoder

    model = TwoHeadImageClassifier(
        encoder=encoder,
        feature_dim=feature_dim,
        num_task_classes=num_task_classes,
        num_subtask_classes=num_subtask_classes,
        freeze_encoder=freeze_encoder,
    )
    return model, feature_dim, weights_name, freeze_encoder


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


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
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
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


def write_confusion_outputs(metrics: dict[str, Any], mappings: dict[str, Any], output_dir: Path, prefix: str) -> None:
    predictions = metrics.get("predictions")
    if not predictions:
        return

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

    combined_ids = [(task_id, subtask_id) for task_id in ordered_task_ids for subtask_id in ordered_subtask_ids]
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
        write_confusion_csv(matrix, labels, output_dir / f"{prefix}_{name}.csv")
        write_confusion_png(matrix, labels, title, output_dir / f"{prefix}_{name}.png")


def write_predictions_csv(metrics: dict[str, Any], mappings: dict[str, Any], metadata_rows: list[dict[str, str]], path: Path) -> None:
    predictions = metrics.get("predictions")
    if not predictions:
        return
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
    fieldnames = metadata_fieldnames + [name for name in prediction_fieldnames if name not in metadata_fieldnames]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, true_task, pred_task, true_subtask, pred_subtask in zip(
            metadata_rows,
            predictions["task_true"],
            predictions["task_pred"],
            predictions["subtask_true"],
            predictions["subtask_pred"],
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
    return None


def write_evaluation_outputs(metrics, mappings, output_dir: Path, prefix: str, metadata_rows=None) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    metrics_path = output_dir / f"{prefix}_metrics.csv"
    write_metrics_csv(metrics, metrics_path)
    write_confusion_outputs(metrics, mappings, output_dir, prefix)
    outputs["metrics_csv"] = metrics_path
    if metadata_rows is not None:
        predictions_path = output_dir / f"{prefix}_predictions.csv"
        write_predictions_csv(metrics, mappings, metadata_rows, predictions_path)
        outputs["predictions_csv"] = predictions_path
    return outputs


def make_loader(dataset, shuffle: bool, generator: torch.Generator | None = None):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=collate,
        generator=generator if shuffle else None,
    )


def make_loaders(train_transform, eval_transform):
    generator = torch.Generator().manual_seed(args.seed)
    train_dataset = make_torch_dataset(
        args.data_root,
        split=args.train_split,
        split_column=args.split_column,
        transform=train_transform,
    )
    val_dataset = make_torch_dataset(
        args.data_root,
        split=args.val_split,
        split_column=args.split_column,
        transform=eval_transform,
    )
    test_dataset = make_torch_dataset(
        args.data_root,
        split=args.test_split,
        split_column=args.split_column,
        transform=eval_transform,
    )
    train_loader = make_loader(train_dataset, shuffle=True, generator=generator)
    val_loader = make_loader(val_dataset, shuffle=False)
    test_loader = make_loader(test_dataset, shuffle=False)

    realtest_loader = None
    realtest_split = getattr(args, "realtest_split", "real_test")
    if (
        realtest_split
        and realtest_split not in (args.train_split, args.val_split, args.test_split)
    ):
        try:
            realtest_dataset = make_torch_dataset(
                args.data_root,
                split=realtest_split,
                split_column=args.split_column,
                transform=eval_transform,
            )
            realtest_loader = make_loader(realtest_dataset, shuffle=False)
        except Exception as exc:
            print(f"[WARN] could not build realtest_loader for split={realtest_split}: {exc}")

    split_sizes = {
        "train": len(train_dataset),
        "val": len(val_dataset),
        "test": len(test_dataset),
        "real_test": len(realtest_loader.dataset) if realtest_loader is not None else 0,
    }
    return train_dataset, train_loader, val_loader, test_loader, realtest_loader, split_sizes


def run_epoch(model, loader, criterion, optimizer, device, train: bool, collect_predictions: bool = False) -> dict[str, Any]:
    model.train(train)
    if model.freeze_encoder:
        model.encoder.eval()

    total_loss = 0.0
    total = 0
    task_correct = 0
    subtask_correct = 0
    predictions = {"task_true": [], "task_pred": [], "subtask_true": [], "subtask_pred": []}

    for images, task_ids, subtask_ids in loader:
        images = images.to(device)
        task_ids = task_ids.to(device)
        subtask_ids = subtask_ids.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)

        task_logits, subtask_logits = model(images)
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


def main() -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / f"{args.model}_{make_run_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    eval_checkpoint_path = resolve_eval_checkpoint_path(args.output_dir)
    eval_checkpoint = None
    if args.eval_only:
        eval_checkpoint = load_checkpoint(eval_checkpoint_path, map_location="cpu")
        args.model = eval_checkpoint.get("model_name", args.model)
        args.weights = eval_checkpoint.get("weights", args.weights)
        args.unfreeze_encoder = not eval_checkpoint.get("freeze_encoder", not args.unfreeze_encoder)

    train_transform = make_transform(train=True)
    eval_transform = make_transform(train=False)
    dataset, train_loader, val_loader, test_loader, realtest_loader, split_sizes = make_loaders(train_transform, eval_transform)
    mappings = dataset.class_mappings
    model, feature_dim, weights_name, freeze_encoder = build_model(
        num_task_classes=len(mappings["task_to_id"]),
        num_subtask_classes=len(mappings["subtask_to_id"]),
    )
    model = model.to(device)
    total_params, trainable_params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    print(
        "[MODEL] "
        f"model={args.model} weights={weights_name} freeze_encoder={freeze_encoder} "
        f"params={total_params:,} trainable={trainable_params:,}"
    )
    print(
        "[DATA] "
        f"train={split_sizes['train']} val={split_sizes['val']} test={split_sizes['test']} "
        f"classes={len(mappings['task_to_id'])} tasks/{len(mappings['subtask_to_id'])} subtasks"
    )

    if args.eval_only:
        model.load_state_dict(eval_checkpoint["model_state_dict"])
        with torch.no_grad():
            test_metrics = run_epoch(model, test_loader, criterion, optimizer, device, train=False, collect_predictions=True)
        outputs = write_evaluation_outputs(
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
        print(f"[DONE] Test metrics CSV: {outputs['metrics_csv']}")
        if "predictions_csv" in outputs:
            print(f"[DONE] Test predictions CSV: {outputs['predictions_csv']}")
        return

    history = []
    best_metric = -1.0
    best_path = run_dir / "baseline_best.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        metric = 0.5 * (val_metrics["task_acc"] + val_metrics["subtask_acc"])
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        extra_msg = ""
        if realtest_loader is not None:
            with torch.no_grad():
                realtest_metrics = run_epoch(model, realtest_loader, criterion, optimizer, device, train=False)
            record["real_test"] = realtest_metrics
            extra_msg = (
                f" | real_test loss={realtest_metrics['loss']:.4f} "
                f"task_acc={realtest_metrics['task_acc']:.4f} "
                f"subtask_acc={realtest_metrics['subtask_acc']:.4f}"
            )
        history.append(record)
        print(
            f"[Epoch {epoch:03d}] "
            f"train loss={train_metrics['loss']:.4f} task_acc={train_metrics['task_acc']:.4f} "
            f"subtask_acc={train_metrics['subtask_acc']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} task_acc={val_metrics['task_acc']:.4f} "
            f"subtask_acc={val_metrics['subtask_acc']:.4f}" + extra_msg
        )
        if metric > best_metric:
            best_metric = metric
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model,
                    "weights": weights_name,
                    "freeze_encoder": freeze_encoder,
                    "feature_dim": feature_dim,
                    "class_mappings": mappings,
                    "args": checkpoint_args(),
                    "epoch": epoch,
                    "metric": metric,
                    "split_sizes": split_sizes,
                    "total_params": total_params,
                    "trainable_params": trainable_params,
                },
                best_path,
            )

    checkpoint = load_checkpoint(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        test_metrics = run_epoch(model, test_loader, criterion, optimizer, device, train=False, collect_predictions=True)
    outputs = write_evaluation_outputs(
        test_metrics,
        mappings,
        run_dir,
        "test",
        metadata_rows=loader_metadata_rows(test_loader),
    )

    final_path = run_dir / "baseline_final.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": args.model,
            "weights": weights_name,
            "freeze_encoder": freeze_encoder,
            "feature_dim": feature_dim,
            "class_mappings": mappings,
            "args": checkpoint_args(),
            "history": history,
            "split_sizes": split_sizes,
            "test_metrics": scalar_metrics(test_metrics),
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
        final_path,
    )
    write_history_csv(history, run_dir / "history.csv")
    print(
        f"[TEST] loss={test_metrics['loss']:.4f} "
        f"task_acc={test_metrics['task_acc']:.4f} "
        f"subtask_acc={test_metrics['subtask_acc']:.4f}"
    )
    print(f"[DONE] Run directory: {run_dir}")
    print(f"[DONE] Best checkpoint: {best_path}")
    print(f"[DONE] Final checkpoint: {final_path}")
    print(f"[DONE] Test metrics CSV: {outputs['metrics_csv']}")
    if "predictions_csv" in outputs:
        print(f"[DONE] Test predictions CSV: {outputs['predictions_csv']}")


if __name__ == "__main__":
    main()
