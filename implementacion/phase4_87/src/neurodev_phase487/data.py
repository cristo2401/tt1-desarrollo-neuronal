"""CIFAR10 train-only reservado como dominio cero-shot 4.87."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from neurodev_phase4.evaluation.neural_data import NeuralTask
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase46.io import canonical_sha256, sha256_file


class CIFAR10TrainReserved:
    def __init__(self, directory: Path, *, split_seed: int = 487080) -> None:
        self.directory = directory.resolve()
        self.split_seed = int(split_seed)
        self.pairs = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
        self._tasks: dict[tuple[int, int], NeuralTask] = {}
        self._images: np.ndarray | None = None
        self._labels: np.ndarray | None = None

    @property
    def evidence(self) -> dict[str, str | bool]:
        files = sorted(self.directory.glob("data_batch_*.bin"))
        return {
            "dataset_hash": canonical_sha256({path.name: sha256_file(path) for path in files}),
            "split_hash": canonical_sha256(
                {"seed": self.split_seed, "pairs": self.pairs, "source": "train_only"}
            ),
            "official_test_loaded": False,
        }

    def tasks(
        self,
        partition: TaskPartition,
        order_seed: int,
        *,
        allow_test: bool = False,
    ) -> tuple[NeuralTask, ...]:
        del partition
        if allow_test:
            raise PermissionError("CIFAR10 official test is prohibited in Phase 4.87")
        pairs = list(self.pairs)
        random.Random(order_seed).shuffle(pairs)
        return tuple(self._task(pair) for pair in pairs)

    def _task(self, pair: tuple[int, int]) -> NeuralTask:
        if pair in self._tasks:
            return self._tasks[pair]
        self._load()
        if self._images is None or self._labels is None:
            raise RuntimeError("CIFAR10 train arrays not loaded")
        train_indices: list[np.ndarray] = []
        evaluation_indices: list[np.ndarray] = []
        for label in pair:
            indices = np.flatnonzero(self._labels == label)
            indices = np.random.default_rng(self.split_seed + 1009 * label).permutation(indices)
            boundary = int(0.80 * len(indices))
            train_indices.append(indices[:boundary])
            evaluation_indices.append(indices[boundary:])
        train = np.random.default_rng(self.split_seed + 7919 * pair[0]).permutation(
            np.concatenate(train_indices)
        )
        evaluate = np.random.default_rng(self.split_seed + 7927 * pair[0]).permutation(
            np.concatenate(evaluation_indices)
        )
        task = NeuralTask(
            task_id=f"CIFAR10_RESERVED_{pair[0]}_{pair[1]}",
            classes=pair,
            train_x=self._tensor(self._images[train]),
            train_y=torch.from_numpy(self._labels[train].astype(np.int64)),
            evaluate_x=self._tensor(self._images[evaluate]),
            evaluate_y=torch.from_numpy(self._labels[evaluate].astype(np.int64)),
            condition="zero_shot_train_reserved_balanced",
        )
        self._tasks[pair] = task
        return task

    def _load(self) -> None:
        if self._images is not None:
            return
        files = sorted(self.directory.glob("data_batch_*.bin"))
        if len(files) != 5:
            raise FileNotFoundError("expected five CIFAR10 training batches")
        records = np.concatenate(
            [np.fromfile(path, dtype=np.uint8).reshape(-1, 3073) for path in files]
        )
        self._labels = records[:, 0].astype(np.int64)
        self._images = records[:, 1:].reshape(-1, 3, 32, 32)

    @staticmethod
    def _tensor(values: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(values.copy()).float().flatten(1)
        return tensor.div_(127.5).sub_(1.0)
