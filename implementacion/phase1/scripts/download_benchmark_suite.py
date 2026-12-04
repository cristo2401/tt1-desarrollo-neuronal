#!/usr/bin/env python3
"""Download and audit the non-training benchmark suite from primary/reliable sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from neurodev.observability.hashing import file_sha256
from neurodev.tasks.fashion_mnist import _read_idx_images, _read_idx_labels


@dataclass(frozen=True, slots=True)
class RemoteFile:
    url: str
    relative_path: str
    md5: str | None = None


MNIST_FILES = (
    RemoteFile(
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
        "mnist/raw/train-images-idx3-ubyte.gz",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    ),
    RemoteFile(
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
        "mnist/raw/train-labels-idx1-ubyte.gz",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    RemoteFile(
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
        "mnist/raw/t10k-images-idx3-ubyte.gz",
        "9fb629c4189551a2d022fa330f9573f3",
    ),
    RemoteFile(
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
        "mnist/raw/t10k-labels-idx1-ubyte.gz",
        "ec29112dd5afa0611ce80d1b7f02629c",
    ),
)

KMNIST_BASE = "https://codh.rois.ac.jp/kmnist/dataset"
KMNIST_FILES = tuple(
    RemoteFile(f"{KMNIST_BASE}/kmnist/{name}", f"kmnist/{name}")
    for name in (
        "kmnist-train-imgs.npz",
        "kmnist-train-labels.npz",
        "kmnist-test-imgs.npz",
        "kmnist-test-labels.npz",
    )
)
K49_FILES = tuple(
    RemoteFile(f"{KMNIST_BASE}/k49/{name}", f"k49/{name}")
    for name in (
        "k49-train-imgs.npz",
        "k49-train-labels.npz",
        "k49-test-imgs.npz",
        "k49-test-labels.npz",
    )
)
CIFAR_FILES = (
    RemoteFile(
        "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
        "cifar10/cifar-10-binary.tar.gz",
        "c32a1d4ab5d03f1284b67883e8d87530",
    ),
    RemoteFile(
        "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
        "cifar100/cifar-100-binary.tar.gz",
        "03b5dce01913d631647c71ecec9e9cb8",
    ),
)


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(root: Path, remote: RemoteFile) -> Path:
    destination = root / remote.relative_path
    if destination.is_file() and (remote.md5 is None or _md5(destination) == remote.md5):
        print(f"verified existing {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    print(f"downloading {remote.url}")
    with urllib.request.urlopen(remote.url, timeout=120) as response, temporary.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    if remote.md5 is not None and _md5(temporary) != remote.md5:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"MD5 mismatch for {remote.relative_path}")
    temporary.replace(destination)
    return destination


def _extract_tar(archive: Path, output_dir: Path) -> None:
    marker = output_dir / ".extracted"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == file_sha256(archive):
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(output_dir, filter="data")
    marker.write_text(file_sha256(archive) + "\n", encoding="utf-8")


def _audit_mnist(root: Path) -> dict[str, Any]:
    raw = root / "mnist" / "raw"
    train_images = _read_idx_images(raw / "train-images-idx3-ubyte.gz")
    train_labels = _read_idx_labels(raw / "train-labels-idx1-ubyte.gz")
    test_images = _read_idx_images(raw / "t10k-images-idx3-ubyte.gz")
    test_labels = _read_idx_labels(raw / "t10k-labels-idx1-ubyte.gz")
    if train_images.shape != (60_000, 28, 28) or test_images.shape != (10_000, 28, 28):
        raise ValueError("MNIST image shapes are invalid")
    return {
        "train_shape": list(train_images.shape),
        "test_shape": list(test_images.shape),
        "train_class_counts": np.bincount(train_labels, minlength=10).tolist(),
        "test_class_counts": np.bincount(test_labels, minlength=10).tolist(),
    }


def _load_npz(path: Path) -> NDArray[Any]:
    with np.load(path, allow_pickle=False) as archive:
        return cast(NDArray[Any], archive[archive.files[0]])


def _audit_kuzushiji(root: Path, name: str, classes: int) -> dict[str, Any]:
    directory = root / name
    prefix = "kmnist" if name == "kmnist" else "k49"
    train_images = _load_npz(directory / f"{prefix}-train-imgs.npz")
    train_labels = _load_npz(directory / f"{prefix}-train-labels.npz")
    test_images = _load_npz(directory / f"{prefix}-test-imgs.npz")
    test_labels = _load_npz(directory / f"{prefix}-test-labels.npz")
    expected_counts = {"kmnist": (60_000, 10_000), "k49": (232_365, 38_547)}
    expected_train, expected_test = expected_counts[name]
    if train_images.shape != (expected_train, 28, 28):
        raise ValueError(f"{name} train image shape is invalid: {train_images.shape}")
    if test_images.shape != (expected_test, 28, 28):
        raise ValueError(f"{name} test image shape is invalid: {test_images.shape}")
    if train_labels.shape != (expected_train,) or test_labels.shape != (expected_test,):
        raise ValueError(f"{name} label shape is invalid")
    return {
        "train_shape": list(train_images.shape),
        "test_shape": list(test_images.shape),
        "classes": classes,
        "train_class_counts": np.bincount(train_labels, minlength=classes).tolist(),
        "test_class_counts": np.bincount(test_labels, minlength=classes).tolist(),
    }


def _audit_cifar10(root: Path) -> dict[str, Any]:
    directory = root / "cifar10" / "extracted" / "cifar-10-batches-bin"
    train_files = sorted(directory.glob("data_batch_*.bin"))
    test_file = directory / "test_batch.bin"
    if len(train_files) != 5:
        raise ValueError("CIFAR-10 must contain five training batches")
    labels: list[np.ndarray] = []
    for path in train_files:
        records = np.fromfile(path, dtype=np.uint8).reshape(-1, 3073)
        labels.append(records[:, 0])
    test = np.fromfile(test_file, dtype=np.uint8).reshape(-1, 3073)
    train_labels = np.concatenate(labels)
    if train_labels.size != 50_000 or test.shape[0] != 10_000:
        raise ValueError("CIFAR-10 record counts are invalid")
    return {
        "train_shape": [50_000, 3, 32, 32],
        "test_shape": [10_000, 3, 32, 32],
        "train_class_counts": np.bincount(train_labels, minlength=10).tolist(),
        "test_class_counts": np.bincount(test[:, 0], minlength=10).tolist(),
    }


def _audit_cifar100(root: Path) -> dict[str, Any]:
    directory = root / "cifar100" / "extracted" / "cifar-100-binary"
    train = np.fromfile(directory / "train.bin", dtype=np.uint8).reshape(-1, 3074)
    test = np.fromfile(directory / "test.bin", dtype=np.uint8).reshape(-1, 3074)
    if train.shape[0] != 50_000 or test.shape[0] != 10_000:
        raise ValueError("CIFAR-100 record counts are invalid")
    return {
        "train_shape": [50_000, 3, 32, 32],
        "test_shape": [10_000, 3, 32, 32],
        "train_fine_class_counts": np.bincount(train[:, 1], minlength=100).tolist(),
        "test_fine_class_counts": np.bincount(test[:, 1], minlength=100).tolist(),
        "train_coarse_class_counts": np.bincount(train[:, 0], minlength=20).tolist(),
        "test_coarse_class_counts": np.bincount(test[:, 0], minlength=20).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("mnist", "kmnist", "k49", "cifar10", "cifar100"),
        default=("mnist", "kmnist", "k49", "cifar10", "cifar100"),
    )
    args = parser.parse_args()
    selected = set(args.datasets)
    files: list[RemoteFile] = []
    if "mnist" in selected:
        files.extend(MNIST_FILES)
    if "kmnist" in selected:
        files.extend(KMNIST_FILES)
    if "k49" in selected:
        files.extend(K49_FILES)
    if "cifar10" in selected or "cifar100" in selected:
        files.extend(
            remote
            for remote in CIFAR_FILES
            if ("cifar10" in remote.relative_path and "cifar10" in selected)
            or ("cifar100" in remote.relative_path and "cifar100" in selected)
        )
    downloaded = [download_file(args.data_root, remote) for remote in files]
    for archive in downloaded:
        if archive.name == "cifar-10-binary.tar.gz":
            _extract_tar(archive, archive.parent / "extracted")
        elif archive.name == "cifar-100-binary.tar.gz":
            _extract_tar(archive, archive.parent / "extracted")

    audits: dict[str, Any] = {}
    if "mnist" in selected:
        audits["mnist"] = _audit_mnist(args.data_root)
    if "kmnist" in selected:
        audits["kmnist"] = _audit_kuzushiji(args.data_root, "kmnist", 10)
    if "k49" in selected:
        audits["k49"] = _audit_kuzushiji(args.data_root, "k49", 49)
    if "cifar10" in selected:
        audits["cifar10"] = _audit_cifar10(args.data_root)
    if "cifar100" in selected:
        audits["cifar100"] = _audit_cifar100(args.data_root)
    manifest = {
        "schema_version": "1.0.0",
        "purpose": "download_and_integrity_audit_only_no_training",
        "sealed_test_policy": "evaluation_only",
        "datasets": audits,
        "sources": {
            "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
            "kmnist_k49": "https://codh.rois.ac.jp/kmnist/dataset/",
            "cifar10_cifar100": "https://www.cs.toronto.edu/~kriz/cifar.html",
        },
        "files": {
            str(path.relative_to(args.data_root)): {
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in downloaded
        },
    }
    output = args.data_root / "benchmark_suite_manifest.json"
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
