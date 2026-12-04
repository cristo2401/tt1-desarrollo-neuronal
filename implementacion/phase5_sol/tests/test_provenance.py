from __future__ import annotations

from pathlib import Path

import torch

from neurodev_phase5sol.provenance import runtime_provenance, source_snapshot


def test_source_snapshot_is_stable_and_ignores_artifacts(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    first = source_snapshot(tmp_path)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "result.json").write_text("{}\n", encoding="utf-8")
    second = source_snapshot(tmp_path)
    assert first.tree_sha256 == second.tree_sha256
    (tmp_path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert source_snapshot(tmp_path).tree_sha256 != first.tree_sha256


def test_runtime_provenance_discloses_device_and_versions() -> None:
    result = runtime_provenance(device=torch.device("cpu"))
    assert result["schema"] == "phase5-sol-runtime-provenance-v1"
    assert result["requested_device"] == "cpu"
    assert isinstance(result["torch"], str)
