from __future__ import annotations

from pathlib import Path

from neurodev_phase5.cli.validate_configs import validate_configs


def test_phase5_configuration_is_frozen_and_training_disabled() -> None:
    root = Path(__file__).resolve().parents[1]
    report = validate_configs(root / "configs")
    assert report["status"] == "PASSED"
    assert report["training_enabled"] is False
    assert report["checkpoint"] == (
        "P5_ANATOMICAL_DIVERGENCE_NOT_EVALUATED_REQUIRES_TRAINING"
    )
