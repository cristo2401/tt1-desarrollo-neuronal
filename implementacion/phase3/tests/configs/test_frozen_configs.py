from __future__ import annotations

from pathlib import Path

from neurodev_phase3.cli.validate_configs import validate_configs


def test_frozen_contracts_and_authorized_training_protocols_validate() -> None:
    report = validate_configs(Path("configs"))
    assert report["status"] == "PASSED"
    assert report["frozen_training_enabled"] is False
    assert report["training_protocols"] == 3
