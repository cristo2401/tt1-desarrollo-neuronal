"""Familias de transferencia convertidas a tareas compatibles con la vida Phase 4."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from neurodev_phase4.evaluation.neural_data import NeuralTask
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase35.data.multidomain import PreparedPartitions
from torch import Tensor


class MultidomainTasks:
    def __init__(self, manifest: Path, groups: int) -> None:
        self.partitions = PreparedPartitions.load(manifest)
        self.groups = groups
        classes = self.partitions.manifest.classes
        if groups <= 0 or classes % groups:
            raise ValueError("class count must be divisible by the predeclared task groups")
        self._cache: dict[int, tuple[NeuralTask, ...]] = {}

    @property
    def input_features(self) -> int:
        return self.partitions.manifest.input_features

    @property
    def classes(self) -> int:
        return self.partitions.manifest.classes

    @property
    def evidence(self) -> dict[str, str | bool]:
        manifest = self.partitions.manifest
        return {
            "dataset_hash": manifest.prepared_sha256,
            "split_hash": manifest.manifest_hash,
            "official_test_loaded": False,
        }

    def tasks(
        self,
        partition: TaskPartition,
        order_seed: int,
        *,
        allow_test: bool = False,
    ) -> tuple[NeuralTask, ...]:
        if partition is not TaskPartition.EVO or allow_test:
            raise PermissionError("Phase 4.5 transfer exposes only train/development")
        if order_seed not in self._cache:
            self._cache[order_seed] = self._build(order_seed)
        return self._cache[order_seed]

    def _build(self, order_seed: int) -> tuple[NeuralTask, ...]:
        classes_per_group = self.classes // self.groups
        labels = list(range(self.classes))
        groups = [
            tuple(labels[start : start + classes_per_group])
            for start in range(0, self.classes, classes_per_group)
        ]
        random.Random(order_seed).shuffle(groups)
        train_all = self.partitions.indices("train")
        development_all = self.partitions.indices("development")
        result: list[NeuralTask] = []
        for index, labels_in_group in enumerate(groups):
            train = _select(train_all, self.partitions.labels, labels_in_group)
            evaluate = _select(development_all, self.partitions.labels, labels_in_group)
            train = _shuffle(train, order_seed + 1009 * (index + 1))
            evaluate = _stratified_interleave(
                evaluate,
                self.partitions.labels,
                labels_in_group,
                order_seed + 2003 * (index + 1),
            )
            train_y = self.partitions.labels[train]
            evaluate_y = self.partitions.labels[evaluate]
            result.append(
                NeuralTask(
                    task_id=(
                        f"{self.partitions.manifest.scenario.upper()}_"
                        + "_".join(str(item) for item in labels_in_group)
                    ),
                    classes=(labels_in_group[0], labels_in_group[-1]),
                    train_x=self.partitions.observations(train),
                    train_y=train_y,
                    evaluate_x=self.partitions.observations(evaluate),
                    evaluate_y=evaluate_y,
                    condition=(
                        f"{self.partitions.manifest.domain};"
                        f"classes_per_task={classes_per_group};development_only"
                    ),
                )
            )
        return tuple(result)


def _select(indices: Tensor, labels: Tensor, selected: tuple[int, ...]) -> Tensor:
    mask = torch.zeros(len(indices), dtype=torch.bool)
    values = labels[indices]
    for label in selected:
        mask |= values == label
    return indices[mask]


def _shuffle(indices: Tensor, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return indices[torch.randperm(len(indices), generator=generator)]


def _stratified_interleave(
    indices: Tensor,
    labels: Tensor,
    selected: tuple[int, ...],
    seed: int,
) -> Tensor:
    per_class = [_shuffle(indices[labels[indices] == label], seed + label) for label in selected]
    output: list[Tensor] = []
    maximum = max(len(item) for item in per_class)
    for position in range(maximum):
        for values in per_class:
            if position < len(values):
                output.append(values[position : position + 1])
    return torch.cat(output)
