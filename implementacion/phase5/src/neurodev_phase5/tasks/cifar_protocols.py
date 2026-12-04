"""Manifests read-only para pilotos CIFAR; no crean loaders de entrenamiento."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CIFARIncrementalProtocol:
    dataset: str
    tasks: int
    classes_per_task: int
    shared_head: bool
    split_name: str

    def __post_init__(self) -> None:
        expected = {"cifar10": 10, "cifar100": 100}[self.dataset]
        if self.tasks * self.classes_per_task != expected:
            raise ValueError("CIFAR task partition does not cover every class exactly")


CIFAR10_5X2 = CIFARIncrementalProtocol("cifar10", 5, 2, True, "5x2")
CIFAR100_10X10 = CIFARIncrementalProtocol("cifar100", 10, 10, True, "10x10")


def verify_local_cifar_archives(data_root: Path) -> dict[str, bool]:
    return {
        "cifar10": (data_root / "cifar10" / "cifar-10-binary.tar.gz").is_file(),
        "cifar100": (data_root / "cifar100" / "cifar-100-binary.tar.gz").is_file(),
    }
