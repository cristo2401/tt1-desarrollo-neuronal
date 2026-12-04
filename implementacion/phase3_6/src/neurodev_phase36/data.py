"""Streams class-incremental construidos sobre datos preparados de Phase 3.5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from neurodev_phase35.data.multidomain import PreparedPartitions
from torch import Tensor


@dataclass(frozen=True, slots=True)
class ContinualTask:
    task_id: int
    classes: tuple[int, ...]
    indices: dict[str, Tensor]


@dataclass(frozen=True, slots=True)
class ContinualStream:
    name: str
    partitions: PreparedPartitions
    tasks: tuple[ContinualTask, ...]
    class_order: tuple[int, ...]

    @classmethod
    def load(
        cls,
        name: str,
        manifest_path: Path,
        *,
        task_count: int,
        seed: int,
    ) -> ContinualStream:
        partitions = PreparedPartitions.load(manifest_path)
        classes = partitions.manifest.classes
        if task_count < 2 or classes % task_count:
            raise ValueError("task count must divide the number of classes")
        generator = torch.Generator().manual_seed(seed + 36_000)
        order = torch.randperm(classes, generator=generator).tolist()
        per_task = classes // task_count
        tasks: list[ContinualTask] = []
        for task_id in range(task_count):
            group = tuple(
                int(item)
                for item in order[task_id * per_task : (task_id + 1) * per_task]
            )
            split_indices: dict[str, Tensor] = {}
            for split in ("train", "development", "validation"):
                candidates = partitions.indices(split)
                mask = torch.zeros(len(candidates), dtype=torch.bool)
                split_labels = partitions.labels[candidates]
                for label in group:
                    mask |= split_labels == label
                selected = candidates[mask]
                if len(selected) == 0:
                    raise ValueError(f"task {task_id} has no examples in {split}")
                split_indices[split] = selected
            tasks.append(ContinualTask(task_id, group, split_indices))
        return cls(name, partitions, tuple(tasks), tuple(int(item) for item in order))

    @property
    def input_features(self) -> int:
        return self.partitions.manifest.input_features

    @property
    def classes(self) -> int:
        return self.partitions.manifest.classes

    def observations(self, indices: Tensor) -> Tensor:
        return self.partitions.observations(indices)

    def labels(self, indices: Tensor) -> Tensor:
        return self.partitions.labels[indices]


class IndexBatchStream:
    """Muestreo cíclico reproducible que no descarta ejemplos minoritarios."""

    def __init__(self, indices: Tensor, batch_size: int, seed: int) -> None:
        if len(indices) == 0 or batch_size <= 0:
            raise ValueError("batch stream requires examples and a positive batch size")
        self.indices = indices.clone()
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.permutation = torch.randperm(len(indices), generator=self.generator)
        self.position = 0

    def next_indices(self) -> Tensor:
        pieces: list[Tensor] = []
        missing = self.batch_size
        while missing:
            available = len(self.permutation) - self.position
            take = min(missing, available)
            positions = self.permutation[self.position : self.position + take]
            pieces.append(self.indices[positions])
            self.position += take
            missing -= take
            if self.position == len(self.permutation):
                self.permutation = torch.randperm(len(self.indices), generator=self.generator)
                self.position = 0
        return torch.cat(pieces)
