"""Dataset integrity and class-balance audit without model training."""

from __future__ import annotations

from typing import Any

import numpy as np

from neurodev.observability.hashing import file_sha256
from neurodev.tasks.fashion_mnist import FashionMNISTRepository


def audit_fashion_mnist(repository: FashionMNISTRepository) -> dict[str, Any]:
    split_counts: dict[str, Any] = {}
    expected_sizes = {
        "train": 42_000,
        "validation": 9_000,
        "meta": 9_000,
        "sealed_test": 10_000,
    }
    expected_per_class = {
        "train": 4_200,
        "validation": 900,
        "meta": 900,
        "sealed_test": 1_000,
    }
    for split, expected_size in expected_sizes.items():
        dataset = repository.dataset(split)
        labels = dataset.labels[dataset.indices]
        counts = np.bincount(labels.astype(np.int64), minlength=10)
        if len(dataset) != expected_size:
            raise ValueError(f"unexpected {split} size: {len(dataset)} != {expected_size}")
        if counts.tolist() != [expected_per_class[split]] * 10:
            raise ValueError(f"{split} is not class-balanced: {counts.tolist()}")
        image, label = dataset[0]
        if tuple(image.shape) != (1, 28, 28) or image.dtype.is_floating_point is False:
            raise ValueError(f"invalid tensor contract for {split}")
        if not 0.0 <= float(image.min()) <= float(image.max()) <= 1.0:
            raise ValueError(f"invalid normalized range for {split}")
        split_counts[split] = {
            "examples": len(dataset),
            "class_counts": counts.tolist(),
            "sample_label": int(label),
            "sample_shape": list(image.shape),
            "sample_range": [float(image.min()), float(image.max())],
        }

    continual_counts: dict[str, Any] = {}
    for index, pair in enumerate(((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)), start=1):
        train_dataset = repository.dataset("train", pair)
        validation_dataset = repository.dataset("validation", pair)
        if len(train_dataset) != 8_400 or len(validation_dataset) != 1_800:
            raise ValueError(f"continual task {index} has an unexpected size")
        continual_counts[f"task_{index}_{pair[0]}_{pair[1]}"] = {
            "classes": list(pair),
            "train_examples": len(train_dataset),
            "validation_examples": len(validation_dataset),
        }

    raw_files = {
        key: {
            "name": path.name,
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for key, path in repository.paths.items()
    }
    return {
        "schema_version": "1.0.0",
        "dataset": "Fashion-MNIST",
        "dataset_hash": repository.dataset_hash,
        "split_hash": repository.manifest.split_hash,
        "split_seed": repository.manifest.seed,
        "raw_files": raw_files,
        "splits": split_counts,
        "continual_tasks": continual_counts,
        "sealed_test_policy": "evaluation_only",
    }

