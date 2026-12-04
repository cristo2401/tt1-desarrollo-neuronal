"""Fashion-MNIST continual con particiones EVO/META/TEST físicamente separadas."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from neurodev_phase4.evaluation.task_families import TaskPartition


@dataclass(frozen=True, slots=True)
class NeuralTask:
    task_id: str
    classes: tuple[int, int]
    train_x: Tensor
    train_y: Tensor
    evaluate_x: Tensor
    evaluate_y: Tensor
    condition: str


class TensorBatchStream:
    def __init__(self, x: Tensor, y: Tensor, batch_size: int, seed: int) -> None:
        if len(y) == 0 or batch_size <= 0:
            raise ValueError("batch stream requires data and a positive batch size")
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(len(y), generator=self.generator)
        self.position = 0

    def next(self) -> tuple[Tensor, Tensor]:
        pieces: list[Tensor] = []
        missing = self.batch_size
        while missing:
            available = len(self.order) - self.position
            take = min(missing, available)
            pieces.append(self.order[self.position : self.position + take])
            self.position += take
            missing -= take
            if self.position == len(self.order):
                self.order = torch.randperm(len(self.y), generator=self.generator)
                self.position = 0
        indices = torch.cat(pieces)
        return self.x[indices], self.y[indices]


class FashionEvolutionData:
    def __init__(
        self,
        data_dir: Path,
        split_manifest: Path,
        evo_pairs: tuple[tuple[int, int], ...],
        meta_pairs: tuple[tuple[int, int], ...],
    ) -> None:
        self.repository = FashionMNISTRepository(data_dir, split_manifest)
        self.evo_pairs = evo_pairs
        self.meta_pairs = meta_pairs
        self._evo_cache: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        self._meta_cache: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        self._test_cache: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}

    @property
    def evidence(self) -> dict[str, str | bool]:
        return {
            "dataset_hash": self.repository.dataset_hash,
            "split_hash": self.repository.manifest.split_hash,
            "official_test_loaded": bool(self._test_cache),
        }

    def tasks(
        self,
        partition: TaskPartition,
        order_seed: int,
        *,
        allow_test: bool = False,
    ) -> tuple[NeuralTask, ...]:
        if partition is TaskPartition.TEST:
            if not allow_test:
                raise PermissionError("T_TEST is sealed until the global freeze")
            return self._test_tasks(order_seed)
        pairs = list(self.evo_pairs if partition is TaskPartition.EVO else self.meta_pairs)
        random.Random(order_seed).shuffle(pairs)
        return tuple(
            self._evo_task(pair) if partition is TaskPartition.EVO else self._meta_task(pair)
            for pair in pairs
        )

    def _evo_task(self, pair: tuple[int, int]) -> NeuralTask:
        if pair not in self._evo_cache:
            train_x, train_y = _to_tensors(self.repository.dataset("train", pair))
            eval_x, eval_y = _to_tensors(self.repository.dataset("validation", pair))
            self._evo_cache[pair] = (train_x, train_y, eval_x, eval_y)
        train_x, train_y, eval_x, eval_y = self._evo_cache[pair]
        pair_index = self.evo_pairs.index(pair)
        condition = ("balanced", "imbalance_5_to_1", "shift_right", "balanced", "imbalance_5_to_1")[
            pair_index
        ]
        transformed_x, transformed_y = train_x, train_y
        transformed_eval = eval_x
        if condition == "imbalance_5_to_1":
            transformed_x, transformed_y = _imbalance(
                train_x, train_y, pair[1], ratio=5, seed=40_000 + pair_index
            )
        elif condition == "shift_right":
            transformed_x = torch.roll(train_x, shifts=1, dims=-1)
            transformed_eval = torch.roll(eval_x, shifts=1, dims=-1)
        return NeuralTask(
            f"EVO_{pair[0]}_{pair[1]}",
            pair,
            transformed_x,
            transformed_y,
            transformed_eval,
            eval_y,
            condition,
        )

    def _meta_task(self, pair: tuple[int, int]) -> NeuralTask:
        if pair not in self._meta_cache:
            values = _to_tensors(self.repository.dataset("meta", pair))
            self._meta_cache[pair] = values
        x, y = self._meta_cache[pair]
        train_indices, eval_indices = _stratified_partition(y, 65, 100, seed=50_000 + pair[0])
        train_x, train_y = x[train_indices], y[train_indices]
        train_x, train_y = _imbalance(
            train_x, train_y, pair[1], ratio=10, seed=60_000 + pair[1]
        )
        train_x = torch.roll(train_x, shifts=-1, dims=-2)
        eval_x = torch.roll(x[eval_indices], shifts=-1, dims=-2)
        return NeuralTask(
            f"META_{pair[0]}_{pair[1]}",
            pair,
            train_x,
            train_y,
            eval_x,
            y[eval_indices],
            "heldout_imbalance_10_to_1_shift_up",
        )

    def _test_tasks(self, order_seed: int) -> tuple[NeuralTask, ...]:
        pairs = list(self.evo_pairs)
        random.Random(order_seed).shuffle(pairs)
        tasks: list[NeuralTask] = []
        for pair in pairs:
            if pair not in self._test_cache:
                self._test_cache[pair] = _to_tensors(
                    self.repository.dataset("sealed_test", pair)
                )
            x, y = self._test_cache[pair]
            tasks.append(
                NeuralTask(
                    f"TEST_{pair[0]}_{pair[1]}",
                    pair,
                    torch.empty(0),
                    torch.empty(0, dtype=torch.long),
                    x,
                    y,
                    "official_test",
                )
            )
        return tuple(tasks)


def task_bundle_hash(tasks: tuple[NeuralTask, ...]) -> str:
    digest = hashlib.sha256()
    for task in tasks:
        digest.update(task.task_id.encode())
        digest.update(task.condition.encode())
        digest.update(task.train_y.numpy().tobytes())
        digest.update(task.evaluate_y.numpy().tobytes())
    return digest.hexdigest()


def _to_tensors(dataset: Dataset[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    loader = DataLoader(dataset, batch_size=4096, shuffle=False, num_workers=0)
    x_parts: list[Tensor] = []
    y_parts: list[Tensor] = []
    for x, y in loader:
        x_parts.append(x)
        y_parts.append(y)
    return torch.cat(x_parts), torch.cat(y_parts)


def _imbalance(
    x: Tensor, y: Tensor, minority: int, *, ratio: int, seed: int
) -> tuple[Tensor, Tensor]:
    majority_indices = torch.nonzero(y != minority, as_tuple=False).flatten()
    minority_indices = torch.nonzero(y == minority, as_tuple=False).flatten()
    generator = torch.Generator().manual_seed(seed)
    keep = max(1, len(minority_indices) // ratio)
    minority_indices = minority_indices[
        torch.randperm(len(minority_indices), generator=generator)[:keep]
    ]
    indices = torch.cat((majority_indices, minority_indices))
    indices = indices[torch.randperm(len(indices), generator=generator)]
    return x[indices], y[indices]


def _stratified_partition(
    labels: Tensor, numerator: int, denominator: int, *, seed: int
) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    train: list[Tensor] = []
    evaluate: list[Tensor] = []
    for label in torch.unique(labels, sorted=True):
        indices = torch.nonzero(labels == label, as_tuple=False).flatten()
        indices = indices[torch.randperm(len(indices), generator=generator)]
        split = len(indices) * numerator // denominator
        train.append(indices[:split])
        evaluate.append(indices[split:])
    return torch.cat(train), torch.cat(evaluate)
