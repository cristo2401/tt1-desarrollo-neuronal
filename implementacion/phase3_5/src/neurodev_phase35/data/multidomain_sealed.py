"""Loaders de test multidominio; ningún runner de entrenamiento puede importar este módulo."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import torch
from neurodev.tasks.benchmark_suite import BenchmarkSuiteRepository
from sklearn.datasets import fetch_20newsgroups  # type: ignore[import-untyped]
from torch import Tensor

from neurodev_phase35.data.multidomain import MultidomainManifest, _load_har, sha256_file


def load_sealed_scenario_test(
    project_dir: Path, manifest_path: Path
) -> tuple[Tensor, Tensor, str]:
    manifest = MultidomainManifest.load(manifest_path)
    descriptor = manifest.sealed_test_descriptor
    loader = str(descriptor["loader"])
    preprocessor = (
        manifest_path.parent / manifest.preprocessor_file
        if manifest.preprocessor_file is not None
        else None
    )
    if loader == "text20":
        if preprocessor is None:
            raise ValueError("text20 requires its frozen TF-IDF preprocessor")
        data_home = project_dir / str(descriptor["data_home"])
        dataset = fetch_20newsgroups(
            subset="test",
            data_home=data_home,
            remove=tuple(str(item) for item in descriptor["remove"]),
            download_if_missing=False,
        )
        vectorizer: Any = joblib.load(preprocessor)
        features = vectorizer.transform(dataset.data).toarray().astype(np.float32)
        labels = np.asarray(dataset.target, dtype=np.int64)
        source_hash = sha256_file(data_home / "20news-bydate_py3.pkz")
    elif loader == "har":
        if preprocessor is None:
            raise ValueError("HAR requires frozen train-only standardization")
        root = project_dir / str(descriptor["dataset_root"])
        features, labels, _, files = _load_har(root, "test")
        with np.load(preprocessor, allow_pickle=False) as values:
            mean = values["mean"]
            std = values["std"]
        features = ((features - mean) / std).astype(np.float32)
        source_hash = _combined_hash(files)
    elif loader in {"k49lt", "cifar100"}:
        if preprocessor is None:
            raise ValueError("vision scenario requires frozen train-only standardization")
        data_root = (project_dir / str(descriptor["data_root"])).resolve()
        repository = BenchmarkSuiteRepository(data_root)
        dataset = (
            repository.dataset("k49", "sealed_test")
            if loader == "k49lt"
            else repository.dataset("cifar100", "sealed_test")
        )
        labels = dataset.labels.astype(np.int64)
        with np.load(preprocessor, allow_pickle=False) as values:
            mean = values["mean"]
            std = values["std"]
        images = dataset.images.astype(np.float32) / 255.0
        if loader == "k49lt":
            features = ((images.reshape(len(images), -1) - mean[0]) / std[0]).astype(np.float32)
            files = (
                data_root / "k49" / "k49-test-imgs.npz",
                data_root / "k49" / "k49-test-labels.npz",
            )
        else:
            normalized = (images - mean[None, :, None, None]) / std[None, :, None, None]
            features = normalized.reshape(len(images), -1).astype(np.float32)
            files = (
                data_root / "cifar100" / "extracted" / "cifar-100-binary" / "test.bin",
            )
        source_hash = _combined_hash(files)
    else:
        raise ValueError(f"unknown sealed multidomain loader {loader!r}")
    return torch.from_numpy(features), torch.from_numpy(labels), source_hash


def _combined_hash(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()
