from __future__ import annotations

from pathlib import Path

import torch

from neurodev_phase35.data.cifar10 import CIFAR10Partitions, CIFAR10SplitManifest
from neurodev_phase35.experiments.runner import load_config, validate_config

PROJECT = Path(__file__).resolve().parents[1]


def test_frozen_config_is_valid() -> None:
    config = load_config(PROJECT / "configs" / "cifar10_capacity.yaml")
    validate_config(config)
    assert config["model"]["hard_parameter_cap"] == 8_000_000


def test_training_runner_cannot_import_sealed_loader() -> None:
    source = (PROJECT / "src" / "neurodev_phase35" / "experiments" / "runner.py").read_text()
    assert "load_sealed_test" not in source
    assert "sealed_test_accessed\": False" in source


def test_uint8_normalization_uses_float_statistics() -> None:
    manifest = CIFAR10SplitManifest(
        "3.5.0",
        1,
        {},
        (0,),
        (0,),
        (0,),
        (0.5, 0.5, 0.5),
        (0.25, 0.25, 0.25),
        "unused",
    )
    partitions = CIFAR10Partitions(
        torch.full((1, 3, 1, 1), 255, dtype=torch.uint8), torch.tensor([0]), manifest
    )
    normalized = partitions.normalize(partitions.images)
    assert normalized.dtype == torch.float32
    assert torch.isfinite(normalized).all()
    assert torch.equal(normalized, torch.full_like(normalized, 2.0))
