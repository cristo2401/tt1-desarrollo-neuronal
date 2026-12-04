from __future__ import annotations

from pathlib import Path

import pytest

from neurodev_phase3.cli.validate_foundation import validate_real_fashion_mnist


@pytest.mark.data
def test_real_fmnist_validation_is_read_only_and_restores_state() -> None:
    report = validate_real_fashion_mnist(Path("../phase1/data/fashion-mnist"), batch_size=16)
    assert report["status"] == "PASSED"
    assert report["execution"] == "CPU_INFERENCE_ONLY_NO_TRAINING"
    assert report["split"] == "validation"
    assert report["model_restored"] is True
    assert report["optimizer_restored"] is True
    assert report["rng_restored"] is True
