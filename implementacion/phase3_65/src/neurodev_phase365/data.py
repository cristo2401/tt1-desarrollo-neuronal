"""Acceso uniforme a familias preparadas con dimensiones incompatibles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from neurodev_phase35.data.multidomain import PreparedPartitions
from torch import Tensor


@dataclass(frozen=True, slots=True)
class FamilyDataset:
    name: str
    partitions: PreparedPartitions

    @classmethod
    def load(cls, name: str, manifest: Path) -> FamilyDataset:
        return cls(name, PreparedPartitions.load(manifest))

    @property
    def input_features(self) -> int:
        return self.partitions.manifest.input_features

    @property
    def classes(self) -> int:
        return self.partitions.manifest.classes

    def indices(self, split: str) -> Tensor:
        return self.partitions.indices(split)

    def observations(self, indices: Tensor) -> Tensor:
        return self.partitions.observations(indices)

    def labels(self, indices: Tensor) -> Tensor:
        return self.partitions.labels[indices]


class IndexBatchStream:
    """Iterador cíclico reproducible; cada muestra reaparece antes de reshuffle."""

    def __init__(self, indices: Tensor, batch_size: int, seed: int) -> None:
        if len(indices) == 0 or batch_size <= 0:
            raise ValueError("batch stream requires data and positive batch size")
        self.indices = indices.clone()
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(len(indices), generator=self.generator)
        self.position = 0

    def next_indices(self) -> Tensor:
        pieces: list[Tensor] = []
        remaining = self.batch_size
        while remaining:
            available = len(self.order) - self.position
            take = min(remaining, available)
            pieces.append(self.indices[self.order[self.position : self.position + take]])
            self.position += take
            remaining -= take
            if self.position == len(self.order):
                self.order = torch.randperm(len(self.indices), generator=self.generator)
                self.position = 0
        return torch.cat(pieces)
