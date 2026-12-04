"""Familias train-only reservadas; nunca cargan los tests oficiales."""

from __future__ import annotations

import gzip
import random
import struct
from pathlib import Path

import numpy as np
import torch
from neurodev_phase4.evaluation.neural_data import NeuralTask
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase46.io import canonical_sha256, sha256_file


class IDXTrainReserved:
    """Convierte el train IDX en cinco tareas 2-clases con split interno 80/20."""

    def __init__(
        self,
        images: Path,
        labels: Path,
        *,
        name: str,
        split_seed: int,
    ) -> None:
        self.images_path = images.resolve()
        self.labels_path = labels.resolve()
        self.name = str(name)
        self.split_seed = int(split_seed)
        self.pairs = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
        self._tasks: dict[tuple[int, int], NeuralTask] = {}
        self._images: np.ndarray | None = None
        self._labels: np.ndarray | None = None

    @property
    def evidence(self) -> dict[str, str | bool]:
        return {
            "dataset_hash": canonical_sha256(
                {
                    "train_images": sha256_file(self.images_path),
                    "train_labels": sha256_file(self.labels_path),
                }
            ),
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
            raise PermissionError(f"{self.name} official test is prohibited in Phase 4.86")
        pairs = list(self.pairs)
        random.Random(order_seed).shuffle(pairs)
        return tuple(self._task(pair) for pair in pairs)

    def _task(self, pair: tuple[int, int]) -> NeuralTask:
        if pair in self._tasks:
            return self._tasks[pair]
        self._load()
        if self._images is None or self._labels is None:
            raise RuntimeError(f"{self.name} train arrays not loaded")
        train_indices: list[np.ndarray] = []
        evaluation_indices: list[np.ndarray] = []
        for label in pair:
            indices = np.flatnonzero(self._labels == label)
            generator = np.random.default_rng(self.split_seed + 1009 * label)
            indices = generator.permutation(indices)
            boundary = int(0.80 * len(indices))
            train_indices.append(indices[:boundary])
            evaluation_indices.append(indices[boundary:])
        train = np.concatenate(train_indices)
        evaluate = np.concatenate(evaluation_indices)
        generator = np.random.default_rng(self.split_seed + 7919 * pair[0])
        train = generator.permutation(train)
        evaluate = generator.permutation(evaluate)
        task = NeuralTask(
            task_id=f"{self.name.upper()}_RESERVED_{pair[0]}_{pair[1]}",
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
        with gzip.open(self.images_path, "rb") as handle:
            magic, count, rows, columns = struct.unpack(">IIII", handle.read(16))
            if magic != 2051:
                raise ValueError(f"invalid IDX image magic {magic}")
            payload = handle.read()
        with gzip.open(self.labels_path, "rb") as handle:
            label_magic, label_count = struct.unpack(">II", handle.read(8))
            if label_magic != 2049:
                raise ValueError(f"invalid IDX label magic {label_magic}")
            label_payload = handle.read()
        if count != label_count or len(payload) != count * rows * columns:
            raise ValueError(f"{self.name} train IDX length mismatch")
        self._images = np.frombuffer(payload, dtype=np.uint8).reshape(count, rows, columns)
        self._labels = np.frombuffer(label_payload, dtype=np.uint8).astype(np.int64)

    @staticmethod
    def _tensor(values: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(values.copy()).float().flatten(1)
        return tensor.div_(127.5).sub_(1.0)
