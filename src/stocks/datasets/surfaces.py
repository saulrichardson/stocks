"""Datasets for option surface tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
import torch
from torch.utils.data import Dataset

from stocks.data.surfaces import SurfaceTensor


class SurfaceDataset(Dataset[torch.Tensor]):
    def __init__(self, files: Iterable[Path]) -> None:
        self.files: List[Path] = list(files)
        if not self.files:
            raise ValueError("SurfaceDataset requires at least one file")

        sample = SurfaceTensor.load(self.files[0])
        self.shape = sample.data.shape

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        tensor = SurfaceTensor.load(self.files[idx])
        return torch.from_numpy(tensor.data.astype(np.float32)).flatten()
