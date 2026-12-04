"""Fashion-MNIST IDX reader and deterministic 70/15/15 split management."""

from __future__ import annotations

import gzip
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from neurodev.observability.hashing import canonical_sha256, files_sha256

RAW_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


@dataclass(frozen=True, slots=True)
class SplitManifest:
    dataset_hash: str
    seed: int
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    meta_indices: tuple[int, ...]
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        groups = (self.train_indices, self.validation_indices, self.meta_indices)
        all_indices = [index for group in groups for index in group]
        if len(all_indices) != len(set(all_indices)):
            raise ValueError("split indices must be disjoint")
        if any(index < 0 for index in all_indices):
            raise ValueError("split indices cannot be negative")

    @property
    def split_hash(self) -> str:
        return canonical_sha256(self.to_dict(include_hash=False))

    def to_dict(self, *, include_hash: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dataset_hash": self.dataset_hash,
            "seed": self.seed,
            "train_indices": list(self.train_indices),
            "validation_indices": list(self.validation_indices),
            "meta_indices": list(self.meta_indices),
        }
        if include_hash:
            payload["split_hash"] = self.split_hash
        return payload

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> SplitManifest:
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected_hash = payload.pop("split_hash")
        manifest = cls(
            dataset_hash=payload["dataset_hash"],
            seed=int(payload["seed"]),
            train_indices=tuple(payload["train_indices"]),
            validation_indices=tuple(payload["validation_indices"]),
            meta_indices=tuple(payload["meta_indices"]),
            schema_version=payload["schema_version"],
        )
        if manifest.split_hash != expected_hash:
            raise ValueError("split manifest hash mismatch")
        return manifest


def stratified_split(
    labels: np.ndarray,
    *,
    seed: int,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional array")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation fractions must leave a meta split")

    rng = np.random.default_rng(seed)
    train: list[int] = []
    validation: list[int] = []
    meta: list[int] = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        count = len(indices)
        train_end = int(count * train_fraction)
        validation_end = train_end + int(count * validation_fraction)
        train.extend(indices[:train_end].tolist())
        validation.extend(indices[train_end:validation_end].tolist())
        meta.extend(indices[validation_end:].tolist())

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(meta)
    return tuple(train), tuple(validation), tuple(meta)


def create_split_manifest(labels: np.ndarray, *, dataset_hash: str, seed: int) -> SplitManifest:
    train, validation, meta = stratified_split(labels, seed=seed)
    return SplitManifest(
        dataset_hash=dataset_hash,
        seed=seed,
        train_indices=train,
        validation_indices=validation,
        meta_indices=meta,
    )


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, columns = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"invalid image IDX magic in {path}: {magic}")
        payload = handle.read()
    expected = count * rows * columns
    if len(payload) != expected:
        raise ValueError(f"truncated image IDX file {path}: {len(payload)} != {expected}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(count, rows, columns).copy()


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"invalid label IDX magic in {path}: {magic}")
        payload = handle.read()
    if len(payload) != count:
        raise ValueError(f"truncated label IDX file {path}: {len(payload)} != {count}")
    return np.frombuffer(payload, dtype=np.uint8).copy()


class FashionMNISTDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, images: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> None:
        if images.shape[0] != labels.shape[0]:
            raise ValueError("image and label counts differ")
        if indices.size and (indices.min() < 0 or indices.max() >= len(labels)):
            raise IndexError("dataset indices are out of range")
        self.images = images
        self.labels = labels
        self.indices = indices.astype(np.int64, copy=True)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor]:
        index = int(self.indices[item])
        image = torch.from_numpy(self.images[index].copy()).to(dtype=torch.float32).div_(255.0)
        image = image.unsqueeze(0)
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return image, label


class FashionMNISTRepository:
    """Read-only repository; it never downloads or creates splits implicitly."""

    def __init__(self, data_dir: Path, split_manifest_path: Path) -> None:
        self.data_dir = data_dir
        self.raw_dir = data_dir / "raw"
        self.paths = {key: self.raw_dir / name for key, name in RAW_FILES.items()}
        missing = [str(path) for path in self.paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Fashion-MNIST raw files are missing; run the explicit download script: "
                + ", ".join(missing)
            )
        self._dataset_hash = files_sha256(self.paths.values())
        self.manifest = SplitManifest.load(split_manifest_path)
        if self.manifest.dataset_hash != self._dataset_hash:
            raise ValueError("dataset files do not match the split manifest")
        self._train_images: np.ndarray | None = None
        self._train_labels: np.ndarray | None = None
        self._test_images: np.ndarray | None = None
        self._test_labels: np.ndarray | None = None

    @property
    def dataset_hash(self) -> str:
        return self._dataset_hash

    def _load_train(self) -> tuple[np.ndarray, np.ndarray]:
        if self._train_images is None or self._train_labels is None:
            self._train_images = _read_idx_images(self.paths["train_images"])
            self._train_labels = _read_idx_labels(self.paths["train_labels"])
        return self._train_images, self._train_labels

    def _load_test(self) -> tuple[np.ndarray, np.ndarray]:
        if self._test_images is None or self._test_labels is None:
            self._test_images = _read_idx_images(self.paths["test_images"])
            self._test_labels = _read_idx_labels(self.paths["test_labels"])
        return self._test_images, self._test_labels

    def dataset(
        self, split: str, class_pair: tuple[int, int] | None = None
    ) -> FashionMNISTDataset:
        if split == "sealed_test":
            images, labels = self._load_test()
            indices = np.arange(labels.size, dtype=np.int64)
        else:
            images, labels = self._load_train()
            split_indices = {
                "train": self.manifest.train_indices,
                "validation": self.manifest.validation_indices,
                "meta": self.manifest.meta_indices,
            }
            if split not in split_indices:
                raise ValueError(f"unknown split {split!r}")
            indices = np.asarray(split_indices[split], dtype=np.int64)

        if class_pair is not None:
            if len(set(class_pair)) != 2:
                raise ValueError("a continual task must contain exactly two distinct classes")
            mask = np.isin(labels[indices], np.asarray(class_pair, dtype=labels.dtype))
            indices = indices[mask]
        return FashionMNISTDataset(images, labels, indices)


def prepare_split_manifest(data_dir: Path, output_path: Path, *, seed: int) -> SplitManifest:
    raw_dir = data_dir / "raw"
    paths = {key: raw_dir / name for key, name in RAW_FILES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("cannot prepare splits; missing: " + ", ".join(missing))
    labels = _read_idx_labels(paths["train_labels"])
    manifest = create_split_manifest(labels, dataset_hash=files_sha256(paths.values()), seed=seed)
    manifest.save(output_path)
    return manifest

