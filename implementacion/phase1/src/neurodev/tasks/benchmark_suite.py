"""Carga read-only y sin torchvision de la suite complementaria local."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from neurodev.tasks.fashion_mnist import _read_idx_images, _read_idx_labels

DatasetName = Literal["mnist", "kmnist", "k49", "cifar10", "cifar100"]
EvaluationSplit = Literal["official_train", "sealed_test"]
Cifar100LabelSpace = Literal["fine", "coarse"]


@dataclass(frozen=True, slots=True)
class BenchmarkMetadata:
    name: DatasetName
    train_examples: int
    test_examples: int
    channels: int
    height: int
    width: int
    classes: int


CATALOG = {
    "mnist": BenchmarkMetadata("mnist", 60_000, 10_000, 1, 28, 28, 10),
    "kmnist": BenchmarkMetadata("kmnist", 60_000, 10_000, 1, 28, 28, 10),
    "k49": BenchmarkMetadata("k49", 232_365, 38_547, 1, 28, 28, 49),
    "cifar10": BenchmarkMetadata("cifar10", 50_000, 10_000, 3, 32, 32, 10),
    "cifar100": BenchmarkMetadata("cifar100", 50_000, 10_000, 3, 32, 32, 100),
}


class ArrayVisionDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, images: NDArray[np.uint8], labels: NDArray[np.uint8]) -> None:
        if images.shape[0] != labels.shape[0]:
            raise ValueError("image and label counts differ")
        if images.ndim != 4:
            raise ValueError("images must use NCHW layout")
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return int(self.labels.size)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image = torch.from_numpy(self.images[index].copy()).to(torch.float32).div_(255.0)
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return image, label


class BenchmarkSuiteRepository:
    """Repository with explicit official-train/sealed-test semantics and no implicit downloads."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = data_root

    def dataset(
        self,
        name: DatasetName,
        split: EvaluationSplit,
        *,
        cifar100_label_space: Cifar100LabelSpace = "fine",
    ) -> ArrayVisionDataset:
        if name == "mnist":
            images, labels = self._mnist(split)
        elif name == "kmnist" or name == "k49":
            images, labels = self._kuzushiji(name, split)
        elif name == "cifar10":
            images, labels = self._cifar10(split)
        else:
            images, labels = self._cifar100(split, cifar100_label_space)
        expected = CATALOG[name]
        expected_examples = (
            expected.train_examples if split == "official_train" else expected.test_examples
        )
        if images.shape != (
            expected_examples,
            expected.channels,
            expected.height,
            expected.width,
        ):
            raise ValueError(f"{name}/{split} has an unexpected image shape: {images.shape}")
        return ArrayVisionDataset(images, labels)

    def _mnist(self, split: EvaluationSplit) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        raw = self.data_root / "mnist" / "raw"
        prefix = "train" if split == "official_train" else "t10k"
        images = _read_idx_images(raw / f"{prefix}-images-idx3-ubyte.gz")[:, None, :, :]
        labels = _read_idx_labels(raw / f"{prefix}-labels-idx1-ubyte.gz")
        return images, labels

    def _kuzushiji(
        self, name: Literal["kmnist", "k49"], split: EvaluationSplit
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        prefix = "kmnist" if name == "kmnist" else "k49"
        part = "train" if split == "official_train" else "test"
        directory = self.data_root / name
        images = _load_npz(directory / f"{prefix}-{part}-imgs.npz")[:, None, :, :]
        labels = _load_npz(directory / f"{prefix}-{part}-labels.npz")
        return images, labels

    def _cifar10(
        self, split: EvaluationSplit
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        directory = self.data_root / "cifar10" / "extracted" / "cifar-10-batches-bin"
        files = (
            sorted(directory.glob("data_batch_*.bin"))
            if split == "official_train"
            else [directory / "test_batch.bin"]
        )
        records = np.concatenate(
            [np.fromfile(path, dtype=np.uint8).reshape(-1, 3073) for path in files]
        )
        images = records[:, 1:].reshape(-1, 3, 32, 32)
        return images, records[:, 0]

    def _cifar100(
        self, split: EvaluationSplit, label_space: Cifar100LabelSpace
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        directory = self.data_root / "cifar100" / "extracted" / "cifar-100-binary"
        filename = "train.bin" if split == "official_train" else "test.bin"
        records = np.fromfile(directory / filename, dtype=np.uint8).reshape(-1, 3074)
        label_column = 1 if label_space == "fine" else 0
        images = records[:, 2:].reshape(-1, 3, 32, 32)
        return images, records[:, label_column]


def _load_npz(path: Path) -> NDArray[np.uint8]:
    with np.load(path, allow_pickle=False) as archive:
        array = archive[archive.files[0]]
    if array.dtype != np.uint8:
        raise ValueError(f"expected uint8 data in {path}")
    return cast(NDArray[np.uint8], array)
