from __future__ import annotations

from pathlib import Path

import pytest

from neurodev_phase4.cli.validate_foundation import validate_foundation


@pytest.mark.data
def test_read_only_fashion_validation_never_trains() -> None:
    root = Path(__file__).resolve().parents[3]
    report = validate_foundation(root / "phase1" / "data" / "fashion-mnist", 16)
    assert report["status"] == "PASSED"
    assert report["neutral_equals_phase3_defaults"] is True
    assert report["g3_status"] == "NOT_EVALUATED_REQUIRES_NEURAL_LIFETIME_TRAINING"
