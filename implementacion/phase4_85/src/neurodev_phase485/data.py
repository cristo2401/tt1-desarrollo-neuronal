"""KMNIST train-only reservado como dominio cero-shot de Phase 4.85."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from neurodev_phase4.evaluation.neural_data import NeuralTask
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase46.io import canonical_sha256, sha256_file


class KMNISTTrainReserved:
    def __init__(self, images: Path, labels: Path, *, split_seed: int = 480080) -> None:
        self.images_path = images.resolve()
        self.labels_path = labels.resolve()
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
            raise PermissionError("KMNIST official test is prohibited in Phase 4.85")
        pairs = list(self.pairs)
        random.Random(order_seed).shuffle(pairs)
        return tuple(self._task(pair) for pair in pairs)

    def _task(self, pair: tuple[int, int]) -> NeuralTask:
        if pair in self._tasks:
            return self._tasks[pair]
        self._load()
        if self._images is None or self._labels is None:
            raise RuntimeError("KMNIST train arrays not loaded")
        train_indices: list[np.ndarray] = []
        eval_indices: list[np.ndarray] = []
        for label in pair:
            indices = np.flatnonzero(self._labels == label)
            generator = np.random.default_rng(self.split_seed + 1009 * label)
            indices = generator.permutation(indices)
            boundary = int(0.80 * len(indices))
            train_indices.append(indices[:boundary])
            eval_indices.append(indices[boundary:])
        train = np.concatenate(train_indices)
        evaluate = np.concatenate(eval_indices)
        generator = np.random.default_rng(self.split_seed + 7919 * pair[0])
        train = generator.permutation(train)
        evaluate = generator.permutation(evaluate)
        task = NeuralTask(
            task_id=f"KMNIST_RESERVED_{pair[0]}_{pair[1]}",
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
        if self._images is None:
            with np.load(self.images_path) as archive:
                self._images = np.asarray(archive[archive.files[0]], dtype=np.uint8)
            with np.load(self.labels_path) as archive:
                self._labels = np.asarray(archive[archive.files[0]], dtype=np.int64)
            if len(self._images) != len(self._labels):
                raise ValueError("KMNIST train images/labels length mismatch")

    @staticmethod
    def _tensor(values: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(values.copy()).float().flatten(1)
        return tensor.div_(127.5).sub_(1.0)
