"""PyTorch dataset for the generated DINO robot subtask dataset."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image


class RobotSubtaskImageDataset:
    """Dataset returning RGB images with task and subtask labels.

    This class intentionally has no hard dependency on torch at import time.
    When torch is installed, it behaves like a standard torch Dataset.
    """

    def __init__(
        self,
        root: str | Path,
        metadata_csv: str | Path | None = None,
        transform: Any | None = None,
        return_metadata: bool = False,
        split: str | None = None,
        split_column: str = "split",
    ):
        self.root = Path(root).expanduser()
        self.metadata_csv = Path(metadata_csv).expanduser() if metadata_csv else self.root / "metadata.csv"
        self.transform = transform
        self.return_metadata = return_metadata
        self.split = split
        self.split_column = split_column
        self.rows = self._filter_rows(self._load_rows(self.metadata_csv))
        self.class_mappings = self._load_mappings(self.root / "class_mappings.json")

    @staticmethod
    def _load_rows(path: Path) -> list[dict[str, str]]:
        with path.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _load_mappings(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _filter_rows(self, rows: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.split is None:
            return rows
        if rows and self.split_column not in rows[0]:
            raise ValueError(f"Metadata has no '{self.split_column}' column. Run prepare_dataset_splits.py first.")
        filtered = [row for row in rows if row.get(self.split_column) == self.split]
        if not filtered:
            raise ValueError(f"No rows found for split '{self.split}' in {self.metadata_csv}")
        return filtered

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.root / row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        task_id = int(row["task_id"])
        subtask_id = int(row["subtask_id"])
        if self.return_metadata:
            return image, task_id, subtask_id, row
        return image, task_id, subtask_id


def make_torch_dataset(*args, **kwargs):
    """Return RobotSubtaskImageDataset wrapped as a torch Dataset subclass."""

    from torch.utils.data import Dataset

    class TorchRobotSubtaskImageDataset(RobotSubtaskImageDataset, Dataset):
        pass

    return TorchRobotSubtaskImageDataset(*args, **kwargs)
