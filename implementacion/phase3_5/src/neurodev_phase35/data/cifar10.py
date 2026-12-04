"""CIFAR-10 con train/development/validation disjuntos y test sellado."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from neurodev.tasks.benchmark_suite import BenchmarkSuiteRepository
from torch import Tensor


@dataclass(frozen=True, slots=True)
class CIFAR10SplitManifest:
    schema_version: str
    seed: int
    source_train_sha256: dict[str, str]
    train_indices: tuple[int, ...]
    development_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    channel_mean: tuple[float, float, float]
    channel_std: tuple[float, float, float]
    manifest_hash: str

    def payload(self, *, include_hash: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "source_train_sha256": self.source_train_sha256,
            "train_indices": list(self.train_indices),
            "development_indices": list(self.development_indices),
            "validation_indices": list(self.validation_indices),
            "channel_mean": list(self.channel_mean),
            "channel_std": list(self.channel_std),
        }
        if include_hash:
            result["manifest_hash"] = self.manifest_hash
        return result

    @classmethod
    def load(cls, path: Path) -> CIFAR10SplitManifest:
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = str(payload.pop("manifest_hash"))
        actual = _canonical_hash(payload)
        if expected != actual:
            raise ValueError("CIFAR-10 split manifest hash mismatch")
        return cls(
            schema_version=str(payload["schema_version"]),
            seed=int(payload["seed"]),
            source_train_sha256={
                str(key): str(value)
                for key, value in cast(dict[str, Any], payload["source_train_sha256"]).items()
            },
            train_indices=tuple(int(item) for item in payload["train_indices"]),
            development_indices=tuple(int(item) for item in payload["development_indices"]),
            validation_indices=tuple(int(item) for item in payload["validation_indices"]),
            channel_mean=cast(tuple[float, float, float], tuple(payload["channel_mean"])),
            channel_std=cast(tuple[float, float, float], tuple(payload["channel_std"])),
            manifest_hash=expected,
        )


@dataclass(frozen=True, slots=True)
class CIFAR10Partitions:
    images: Tensor
    labels: Tensor
    manifest: CIFAR10SplitManifest

    def indices(self, split: str) -> Tensor:
        values = {
            "train": self.manifest.train_indices,
            "development": self.manifest.development_indices,
            "validation": self.manifest.validation_indices,
        }
        if split not in values:
            raise ValueError(f"unknown unsealed split {split!r}")
        return torch.tensor(values[split], dtype=torch.long)

    def normalize(self, images: Tensor) -> Tensor:
        normalized = images.to(torch.float32).div_(255.0)
        mean = normalized.new_tensor(self.manifest.channel_mean).view(1, 3, 1, 1)
        std = normalized.new_tensor(self.manifest.channel_std).view(1, 3, 1, 1)
        return (normalized - mean) / std


def prepare_manifest(
    data_root: Path,
    output_path: Path,
    *,
    seed: int,
    train_fraction: float,
    development_fraction: float,
    validation_fraction: float,
) -> CIFAR10SplitManifest:
    fractions = train_fraction + development_fraction + validation_fraction
    if abs(fractions - 1.0) > 1e-9 or min(
        train_fraction, development_fraction, validation_fraction
    ) <= 0:
        raise ValueError("CIFAR-10 split fractions must be positive and sum to one")
    dataset = BenchmarkSuiteRepository(data_root).dataset("cifar10", "official_train")
    images = dataset.images
    labels = dataset.labels
    rng = np.random.default_rng(seed)
    train: list[int] = []
    development: list[int] = []
    validation: list[int] = []
    for label in sorted(int(item) for item in np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        train_end = round(len(indices) * train_fraction)
        development_end = train_end + round(len(indices) * development_fraction)
        train.extend(int(item) for item in indices[:train_end])
        development.extend(int(item) for item in indices[train_end:development_end])
        validation.extend(int(item) for item in indices[development_end:])
    rng.shuffle(train)
    rng.shuffle(development)
    rng.shuffle(validation)
    _validate_partition(train, development, validation, len(labels))
    mean, std = _training_statistics(images, np.asarray(train, dtype=np.int64))
    source_hashes = _training_source_hashes(data_root)
    payload: dict[str, Any] = {
        "schema_version": "3.5.0",
        "seed": seed,
        "source_train_sha256": source_hashes,
        "train_indices": train,
        "development_indices": development,
        "validation_indices": validation,
        "channel_mean": list(mean),
        "channel_std": list(std),
    }
    manifest = CIFAR10SplitManifest(
        schema_version="3.5.0",
        seed=seed,
        source_train_sha256=source_hashes,
        train_indices=tuple(train),
        development_indices=tuple(development),
        validation_indices=tuple(validation),
        channel_mean=mean,
        channel_std=std,
        manifest_hash=_canonical_hash(payload),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest.payload(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output_path)
    return manifest


def load_unsealed_partitions(
    data_root: Path, manifest_path: Path
) -> CIFAR10Partitions:
    manifest = CIFAR10SplitManifest.load(manifest_path)
    if manifest.source_train_sha256 != _training_source_hashes(data_root):
        raise ValueError("CIFAR-10 training files differ from the frozen manifest")
    dataset = BenchmarkSuiteRepository(data_root).dataset("cifar10", "official_train")
    images = torch.from_numpy(dataset.images)
    labels = torch.from_numpy(dataset.labels.astype(np.int64, copy=True))
    return CIFAR10Partitions(images, labels, manifest)


def load_sealed_test(data_root: Path) -> tuple[Tensor, Tensor, str]:
    """Único acceso semántico al test; no importar desde el runner de entrenamiento."""
    dataset = BenchmarkSuiteRepository(data_root).dataset("cifar10", "sealed_test")
    test_file = (
        data_root
        / "cifar10"
        / "extracted"
        / "cifar-10-batches-bin"
        / "test_batch.bin"
    )
    return (
        torch.from_numpy(dataset.images),
        torch.from_numpy(dataset.labels.astype(np.int64, copy=True)),
        _sha256(test_file),
    )


def class_counts(labels: Tensor, indices: Tensor) -> list[int]:
    return torch.bincount(labels[indices], minlength=10).tolist()


def _training_statistics(
    images: np.ndarray, train_indices: np.ndarray
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_square_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for offset in range(0, len(train_indices), 2048):
        chunk = images[train_indices[offset : offset + 2048]].astype(np.float64) / 255.0
        channel_sum += chunk.sum(axis=(0, 2, 3))
        channel_square_sum += np.square(chunk).sum(axis=(0, 2, 3))
        pixel_count += chunk.shape[0] * chunk.shape[2] * chunk.shape[3]
    mean_array = channel_sum / pixel_count
    variance = channel_square_sum / pixel_count - np.square(mean_array)
    std_array = np.sqrt(np.maximum(variance, 0.0))
    if np.any(std_array <= 0):
        raise ValueError("CIFAR-10 train normalization has zero variance")
    mean = cast(tuple[float, float, float], tuple(float(item) for item in mean_array))
    std = cast(tuple[float, float, float], tuple(float(item) for item in std_array))
    return mean, std


def _validate_partition(
    train: list[int], development: list[int], validation: list[int], total: int
) -> None:
    combined = train + development + validation
    if len(combined) != total or len(set(combined)) != total:
        raise ValueError("CIFAR-10 unsealed partitions must be disjoint and exhaustive")
    if min(combined) < 0 or max(combined) >= total:
        raise ValueError("CIFAR-10 split index out of range")


def _training_source_hashes(data_root: Path) -> dict[str, str]:
    directory = data_root / "cifar10" / "extracted" / "cifar-10-batches-bin"
    files = sorted(directory.glob("data_batch_*.bin"))
    if len(files) != 5:
        raise FileNotFoundError("five CIFAR-10 training batches are required")
    return {path.name: _sha256(path) for path in files}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
