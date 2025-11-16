"""Torch dataset helpers for intraday regime modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import torch
from torch.utils.data import Dataset

from stocks.features.regime import RegimeSample


@dataclass
class TensorBatch:
    features: torch.Tensor
    labels: torch.Tensor


class RegimeDataset(Dataset[RegimeSample]):
    """Simple dataset wrapping a collection of RegimeSample objects."""

    def __init__(self, samples: Iterable[RegimeSample]) -> None:
        self.samples: List[RegimeSample] = list(samples)
        if not self.samples:
            raise ValueError("RegimeDataset requires at least one sample")

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.samples)

    def __getitem__(self, idx: int) -> RegimeSample:
        return self.samples[idx]

    @property
    def feature_shape(self) -> tuple[int, int]:
        sample = self.samples[0]
        return sample.features.shape

    def to_tensors(self) -> TensorBatch:
        feats = np.stack([sample.features for sample in self.samples], axis=0)
        labels = np.array([sample.label for sample in self.samples], dtype=np.float32)
        return TensorBatch(
            features=torch.from_numpy(feats.astype(np.float32)),
            labels=torch.from_numpy(labels),
        )
