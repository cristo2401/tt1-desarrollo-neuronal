"""Preparación reproducible de escenarios multidominio sin abrir sus tests oficiales."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import joblib  # type: ignore[import-untyped]
import numpy as np
import torch
from neurodev.tasks.benchmark_suite import BenchmarkSuiteRepository
from sklearn.datasets import fetch_20newsgroups  # type: ignore[import-untyped]
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]
from torch import Tensor

SCENARIOS = ("text20", "har", "k49lt", "cifar100")


@dataclass(frozen=True, slots=True)
class MultidomainManifest:
    schema_version: str
    scenario: str
    domain: str
    source: str
    seed: int
    input_features: int
    classes: int
    class_names: tuple[str, ...]
    primary_metric: str
    prepared_file: str
    prepared_sha256: str
    preprocessor_file: str | None
    preprocessor_sha256: str | None
    source_train_sha256: dict[str, str]
    split_counts: dict[str, int]
    train_class_counts: tuple[int, ...]
    imbalance_ratio: float
    sealed_test_descriptor: dict[str, Any]
    manifest_hash: str

    def payload(self, *, include_hash: bool = True) -> dict[str, Any]:
        result = {
            "schema_version": self.schema_version,
            "scenario": self.scenario,
            "domain": self.domain,
            "source": self.source,
            "seed": self.seed,
            "input_features": self.input_features,
            "classes": self.classes,
            "class_names": list(self.class_names),
            "primary_metric": self.primary_metric,
            "prepared_file": self.prepared_file,
            "prepared_sha256": self.prepared_sha256,
            "preprocessor_file": self.preprocessor_file,
            "preprocessor_sha256": self.preprocessor_sha256,
            "source_train_sha256": self.source_train_sha256,
            "split_counts": self.split_counts,
            "train_class_counts": list(self.train_class_counts),
            "imbalance_ratio": self.imbalance_ratio,
            "sealed_test_descriptor": self.sealed_test_descriptor,
        }
        if include_hash:
            result["manifest_hash"] = self.manifest_hash
        return result

    @classmethod
    def load(cls, path: Path) -> MultidomainManifest:
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = str(payload.pop("manifest_hash"))
        if canonical_hash(payload) != expected:
            raise ValueError("multidomain manifest hash mismatch")
        manifest = cls(
            schema_version=str(payload["schema_version"]),
            scenario=str(payload["scenario"]),
            domain=str(payload["domain"]),
            source=str(payload["source"]),
            seed=int(payload["seed"]),
            input_features=int(payload["input_features"]),
            classes=int(payload["classes"]),
            class_names=tuple(str(item) for item in payload["class_names"]),
            primary_metric=str(payload["primary_metric"]),
            prepared_file=str(payload["prepared_file"]),
            prepared_sha256=str(payload["prepared_sha256"]),
            preprocessor_file=(
                str(payload["preprocessor_file"])
                if payload["preprocessor_file"] is not None
                else None
            ),
            preprocessor_sha256=(
                str(payload["preprocessor_sha256"])
                if payload["preprocessor_sha256"] is not None
                else None
            ),
            source_train_sha256={
                str(key): str(value)
                for key, value in cast(dict[str, Any], payload["source_train_sha256"]).items()
            },
            split_counts={
                str(key): int(value)
                for key, value in cast(dict[str, Any], payload["split_counts"]).items()
            },
            train_class_counts=tuple(int(item) for item in payload["train_class_counts"]),
            imbalance_ratio=float(payload["imbalance_ratio"]),
            sealed_test_descriptor=cast(dict[str, Any], payload["sealed_test_descriptor"]),
            manifest_hash=expected,
        )
        prepared = path.parent / manifest.prepared_file
        if sha256_file(prepared) != manifest.prepared_sha256:
            raise ValueError("prepared tensor hash differs from manifest")
        if manifest.preprocessor_file is not None:
            preprocessor = path.parent / manifest.preprocessor_file
            if sha256_file(preprocessor) != manifest.preprocessor_sha256:
                raise ValueError("preprocessor hash differs from manifest")
        return manifest


@dataclass(frozen=True, slots=True)
class PreparedPartitions:
    features: Tensor
    labels: Tensor
    split_indices: dict[str, Tensor]
    class_weights: Tensor
    manifest: MultidomainManifest

    @classmethod
    def load(cls, manifest_path: Path) -> PreparedPartitions:
        manifest = MultidomainManifest.load(manifest_path)
        payload = cast(
            dict[str, Any],
            torch.load(
                manifest_path.parent / manifest.prepared_file,
                map_location="cpu",
                weights_only=True,
            ),
        )
        if str(payload["scenario"]) != manifest.scenario:
            raise ValueError("prepared scenario differs from manifest")
        features = cast(Tensor, payload["features"])
        labels = cast(Tensor, payload["labels"])
        split_indices = {
            str(key): cast(Tensor, value)
            for key, value in cast(dict[str, Any], payload["splits"]).items()
        }
        class_weights = cast(Tensor, payload["class_weights"])
        if features.ndim != 2 or features.shape[1] != manifest.input_features:
            raise ValueError("prepared feature shape differs from manifest")
        if labels.shape != (features.shape[0],):
            raise ValueError("prepared labels do not align with features")
        return cls(features, labels, split_indices, class_weights, manifest)

    def indices(self, split: str) -> Tensor:
        if split not in self.split_indices:
            raise ValueError(f"unknown multidomain split {split!r}")
        return self.split_indices[split]

    def observations(self, indices: Tensor) -> Tensor:
        return self.features[indices].to(torch.float32)


def prepare_scenario(project_dir: Path, scenario: str, *, seed: int) -> Path:
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    destination = project_dir / "data_multidomain" / scenario
    destination.mkdir(parents=True, exist_ok=True)
    if scenario == "text20":
        details = _prepare_text20(project_dir, destination, seed)
    elif scenario == "har":
        details = _prepare_har(project_dir, destination, seed)
    elif scenario == "k49lt":
        details = _prepare_k49lt(project_dir, destination, seed)
    else:
        details = _prepare_cifar100(project_dir, destination, seed)
    return _save_prepared(destination, seed=seed, **details)


def _prepare_text20(project_dir: Path, destination: Path, seed: int) -> dict[str, Any]:
    data_home = project_dir / "data_multidomain" / "20newsgroups"
    dataset = fetch_20newsgroups(
        subset="train",
        data_home=data_home,
        remove=("headers", "footers", "quotes"),
        download_if_missing=False,
    )
    labels = np.asarray(dataset.target, dtype=np.int64)
    splits = _stratified_splits(labels, seed, 0.80, 0.10)
    vectorizer = TfidfVectorizer(
        max_features=4096,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        norm="l2",
        strip_accents="unicode",
        dtype=np.float32,
    )
    train_texts = [dataset.data[int(index)] for index in splits["train"]]
    vectorizer.fit(train_texts)
    features = vectorizer.transform(dataset.data).toarray().astype(np.float16)
    preprocessor = destination / "tfidf.joblib"
    joblib.dump(vectorizer, preprocessor, compress=3)
    archive = data_home / "20news-bydate_py3.pkz"
    return {
        "domain": "text",
        "source": "20 Newsgroups via scikit-learn, metadata removed",
        "features": features,
        "labels": labels,
        "splits": splits,
        "classes": 20,
        "class_names": tuple(str(item) for item in dataset.target_names),
        "primary_metric": "balanced_accuracy",
        "class_weights": np.ones(20, dtype=np.float32),
        "preprocessor": preprocessor,
        "source_hashes": {archive.name: sha256_file(archive)},
        "sealed_test_descriptor": {
            "loader": "text20",
            "data_home": str(data_home.relative_to(project_dir)),
            "remove": ["headers", "footers", "quotes"],
        },
    }


def _prepare_har(project_dir: Path, destination: Path, seed: int) -> dict[str, Any]:
    root = project_dir / "data_multidomain" / "uci_har" / "extracted" / "UCI HAR Dataset"
    features, labels, subjects, source_files = _load_har(root, "train")
    splits = _group_splits(labels, subjects, seed)
    train = features[splits["train"]]
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    normalized = ((features - mean) / std).astype(np.float16)
    preprocessor = destination / "standardization.npz"
    np.savez_compressed(preprocessor, mean=mean, std=std)
    return {
        "domain": "time_series",
        "source": "UCI HAR raw inertial signals, subject-disjoint splits",
        "features": normalized,
        "labels": labels,
        "splits": splits,
        "classes": 6,
        "class_names": (
            "walking",
            "walking_upstairs",
            "walking_downstairs",
            "sitting",
            "standing",
            "laying",
        ),
        "primary_metric": "balanced_accuracy",
        "class_weights": np.ones(6, dtype=np.float32),
        "preprocessor": preprocessor,
        "source_hashes": {
            str(path.relative_to(root)): sha256_file(path) for path in source_files
        },
        "sealed_test_descriptor": {
            "loader": "har",
            "dataset_root": str(root.relative_to(project_dir)),
            "channels": 9,
            "timesteps": 128,
        },
    }


def _prepare_k49lt(project_dir: Path, destination: Path, seed: int) -> dict[str, Any]:
    data_root = project_dir.parent / "phase1" / "data"
    dataset = BenchmarkSuiteRepository(data_root).dataset("k49", "official_train")
    labels = dataset.labels.astype(np.int64)
    rng = np.random.default_rng(seed)
    train_source: list[int] = []
    development_source: list[int] = []
    validation_source: list[int] = []
    targets = np.rint(4000 * np.power(100.0, -np.arange(49) / 48.0)).astype(int)
    available_by_label: dict[int, np.ndarray] = {}
    for label in range(49):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        development_source.extend(int(item) for item in indices[:100])
        validation_source.extend(int(item) for item in indices[100:200])
        available_by_label[label] = indices[200:]
    abundance_order = sorted(
        available_by_label,
        key=lambda item: len(available_by_label[item]),
        reverse=True,
    )
    for rank, label in enumerate(abundance_order):
        available = available_by_label[label]
        target = int(targets[rank])
        if len(available) < target:
            raise ValueError(f"K49 class {label} cannot satisfy long-tail target")
        train_source.extend(int(item) for item in available[:target])
    rng.shuffle(train_source)
    rng.shuffle(development_source)
    rng.shuffle(validation_source)
    ordered = np.asarray(train_source + development_source + validation_source, dtype=np.int64)
    selected_labels = labels[ordered]
    raw = dataset.images[ordered].reshape(len(ordered), -1).astype(np.float32) / 255.0
    train_end = len(train_source)
    development_end = train_end + len(development_source)
    mean = np.asarray([raw[:train_end].mean(dtype=np.float64)], dtype=np.float32)
    std = np.asarray([raw[:train_end].std(dtype=np.float64)], dtype=np.float32)
    normalized = ((raw - mean[0]) / max(float(std[0]), 1e-6)).astype(np.float16)
    splits = {
        "train": np.arange(0, train_end, dtype=np.int64),
        "development": np.arange(train_end, development_end, dtype=np.int64),
        "validation": np.arange(development_end, len(ordered), dtype=np.int64),
    }
    train_counts = np.bincount(selected_labels[splits["train"]], minlength=49)
    class_weights = np.sqrt(train_counts.max() / train_counts).astype(np.float32)
    class_weights /= class_weights.mean()
    preprocessor = destination / "standardization.npz"
    np.savez_compressed(preprocessor, mean=mean, std=std)
    source_files = (
        data_root / "k49" / "k49-train-imgs.npz",
        data_root / "k49" / "k49-train-labels.npz",
    )
    return {
        "domain": "imbalanced_vision",
        "source": "Kuzushiji-49 long-tail IR=100 derived from official train",
        "features": normalized,
        "labels": selected_labels,
        "splits": splits,
        "classes": 49,
        "class_names": tuple(f"k49_{index}" for index in range(49)),
        "primary_metric": "balanced_accuracy",
        "class_weights": class_weights,
        "preprocessor": preprocessor,
        "source_hashes": {path.name: sha256_file(path) for path in source_files},
        "sealed_test_descriptor": {
            "loader": "k49lt",
            "data_root": "../phase1/data",
        },
    }


def _prepare_cifar100(project_dir: Path, destination: Path, seed: int) -> dict[str, Any]:
    data_root = project_dir.parent / "phase1" / "data"
    dataset = BenchmarkSuiteRepository(data_root).dataset("cifar100", "official_train")
    labels = dataset.labels.astype(np.int64)
    splits = _stratified_splits(labels, seed, 0.80, 0.10)
    images = dataset.images.astype(np.float32) / 255.0
    train = images[splits["train"]]
    mean = train.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    std = train.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    normalized = ((images - mean[None, :, None, None]) / std[None, :, None, None]).reshape(
        len(images), -1
    )
    preprocessor = destination / "standardization.npz"
    np.savez_compressed(preprocessor, mean=mean, std=std)
    train_file = data_root / "cifar100" / "extracted" / "cifar-100-binary" / "train.bin"
    return {
        "domain": "hard_vision",
        "source": "CIFAR-100 fine labels",
        "features": normalized.astype(np.float16),
        "labels": labels,
        "splits": splits,
        "classes": 100,
        "class_names": tuple(f"cifar100_{index}" for index in range(100)),
        "primary_metric": "balanced_accuracy",
        "class_weights": np.ones(100, dtype=np.float32),
        "preprocessor": preprocessor,
        "source_hashes": {train_file.name: sha256_file(train_file)},
        "sealed_test_descriptor": {
            "loader": "cifar100",
            "data_root": "../phase1/data",
        },
    }


def _save_prepared(
    destination: Path,
    *,
    seed: int,
    domain: str,
    source: str,
    features: np.ndarray,
    labels: np.ndarray,
    splits: dict[str, np.ndarray],
    classes: int,
    class_names: tuple[str, ...],
    primary_metric: str,
    class_weights: np.ndarray,
    preprocessor: Path | None,
    source_hashes: dict[str, str],
    sealed_test_descriptor: dict[str, Any],
) -> Path:
    scenario = destination.name
    prepared = destination / "unsealed.pt"
    payload = {
        "schema_version": "3.5.1",
        "scenario": scenario,
        "features": torch.from_numpy(features),
        "labels": torch.from_numpy(labels.astype(np.int64, copy=False)),
        "splits": {key: torch.from_numpy(value) for key, value in splits.items()},
        "class_weights": torch.from_numpy(class_weights),
    }
    temporary = prepared.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(prepared)
    train_counts = np.bincount(labels[splits["train"]], minlength=classes)
    nonzero = train_counts[train_counts > 0]
    preprocessor_name = preprocessor.name if preprocessor is not None else None
    preprocessor_hash = sha256_file(preprocessor) if preprocessor is not None else None
    manifest_payload: dict[str, Any] = {
        "schema_version": "3.5.1",
        "scenario": scenario,
        "domain": domain,
        "source": source,
        "seed": seed,
        "input_features": int(features.shape[1]),
        "classes": classes,
        "class_names": list(class_names),
        "primary_metric": primary_metric,
        "prepared_file": prepared.name,
        "prepared_sha256": sha256_file(prepared),
        "preprocessor_file": preprocessor_name,
        "preprocessor_sha256": preprocessor_hash,
        "source_train_sha256": source_hashes,
        "split_counts": {key: len(value) for key, value in splits.items()},
        "train_class_counts": train_counts.tolist(),
        "imbalance_ratio": float(nonzero.max() / nonzero.min()),
        "sealed_test_descriptor": sealed_test_descriptor,
    }
    manifest_payload["manifest_hash"] = canonical_hash(manifest_payload)
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    MultidomainManifest.load(manifest_path)
    return manifest_path


def _stratified_splits(
    labels: np.ndarray, seed: int, train_fraction: float, development_fraction: float
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    values: dict[str, list[int]] = {"train": [], "development": [], "validation": []}
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        train_end = round(len(indices) * train_fraction)
        development_end = train_end + round(len(indices) * development_fraction)
        values["train"].extend(int(item) for item in indices[:train_end])
        values["development"].extend(int(item) for item in indices[train_end:development_end])
        values["validation"].extend(int(item) for item in indices[development_end:])
    result: dict[str, np.ndarray] = {}
    for split, split_values in values.items():
        rng.shuffle(split_values)
        result[split] = np.asarray(split_values, dtype=np.int64)
    _validate_splits(result, len(labels))
    return result


def _group_splits(labels: np.ndarray, subjects: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    unique = np.unique(subjects)
    for attempt in range(1000):
        rng = np.random.default_rng(seed + attempt)
        order = rng.permutation(unique)
        groups = {
            "train": order[:15],
            "development": order[15:18],
            "validation": order[18:],
        }
        result = {
            split: np.flatnonzero(np.isin(subjects, group)).astype(np.int64)
            for split, group in groups.items()
        }
        if all(len(np.unique(labels[indices])) == 6 for indices in result.values()):
            _validate_splits(result, len(labels))
            return result
    raise RuntimeError("unable to construct class-complete subject-disjoint HAR split")


def _validate_splits(splits: dict[str, np.ndarray], total: int) -> None:
    combined = np.concatenate([splits[key] for key in ("train", "development", "validation")])
    if len(combined) != total or len(np.unique(combined)) != total:
        raise ValueError("unsealed multidomain splits must be disjoint and exhaustive")


def _load_har(
    root: Path, split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[Path, ...]]:
    directory = root / split / "Inertial Signals"
    files = tuple(sorted(directory.glob(f"*_{split}.txt")))
    if len(files) != 9:
        raise FileNotFoundError(f"expected nine UCI-HAR inertial signal files for {split}")
    channels = [np.loadtxt(path, dtype=np.float32) for path in files]
    features = np.stack(channels, axis=1).reshape(len(channels[0]), -1)
    label_file = root / split / f"y_{split}.txt"
    subject_file = root / split / f"subject_{split}.txt"
    labels = np.loadtxt(label_file, dtype=np.int64) - 1
    subjects = np.loadtxt(subject_file, dtype=np.int64)
    return features, labels, subjects, (*files, label_file, subject_file)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
