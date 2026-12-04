from __future__ import annotations

from pathlib import Path

from neurodev_phase2.cli.validate_configs import validate_config_tree

PROJECT = Path(__file__).resolve().parents[2]


def test_every_canonical_config_is_safe_and_valid() -> None:
    report = validate_config_tree(PROJECT / "configs")
    assert len(report) == 9
    assert all(item["status"] == "VALIDATED_NOT_EXECUTED" for item in report)
