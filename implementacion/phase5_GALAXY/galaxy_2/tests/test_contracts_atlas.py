from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.contracts import (
    CausalMetrics,
    ProposalProbability,
    SearchBudget,
    canonical_sha256,
)
from neurodev_galaxy2.provenance import (
    build_dependency_lock,
    load_dependency_lock,
    verify_project_snapshot,
)


def test_contracts_are_finite_and_auditable() -> None:
    probability = ProposalProbability(0.5, 0.25, 0.5, 1.0, 0.25)
    assert probability.joint == pytest.approx(0.015625)
    metrics = CausalMetrics(0.1, 0.2, 0.05, -0.005, 0.01, 0.03, 12, 34, 0)
    assert metrics.qualified
    assert metrics.quality == pytest.approx(0.135)
    assert metrics.to_dict()["recovery_auc_delta"] == pytest.approx(0.03)
    assert SearchBudget().maximum_unique_short == 512


def test_atlas_is_append_only_and_hash_chained(tmp_path: Path) -> None:
    atlas = AtlasStore(tmp_path / "atlas")
    first = atlas.append("PROPOSAL", {"value": 1})
    second = atlas.append("EVALUATION", {"value": 2})
    assert second.previous_sha256 == first.event_sha256
    program = {"canonical_program_sha256": "a" * 64, "schema": "test"}
    path = atlas.put_program("a" * 64, program)
    assert atlas.put_program("a" * 64, program) == path
    with pytest.raises(ValueError, match="change"):
        atlas.put_program("a" * 64, {**program, "schema": "changed"})
    snapshot = atlas.snapshot(dependency_lock_sha256="b" * 64)
    assert snapshot["event_count"] == 2
    assert (
        canonical_sha256({k: v for k, v in snapshot.items() if k != "snapshot_sha256"})
        == snapshot["snapshot_sha256"]
    )
    event_path = min((tmp_path / "atlas/events").glob("*.json"))
    tampered = json.loads(event_path.read_text())
    tampered["payload"]["value"] = 7
    event_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="hash mismatch"):
        atlas.read_events()


def test_atlas_snapshot_detects_program_mutation(tmp_path: Path) -> None:
    atlas = AtlasStore(tmp_path / "atlas")
    atlas.append("PROPOSAL", {"value": 1})
    program = {"canonical_program_sha256": "a" * 64, "schema": "test"}
    path = atlas.put_program("a" * 64, program)
    before = atlas.snapshot(dependency_lock_sha256="b" * 64)
    changed = dict(program)
    changed["schema"] = "mutated"
    path.write_text(json.dumps(changed))
    after = atlas.snapshot(dependency_lock_sha256="b" * 64)
    assert after != before
    assert after["program_files"] != before["program_files"]


def test_real_r2_dependency_lock_roundtrip(tmp_path: Path) -> None:
    galaxy2 = Path(__file__).resolve().parents[1]
    galaxy1 = galaxy2.parent / "galaxy_1"
    wheel = next((galaxy2 / "vendor/r2_core").glob("*.whl"))
    lock = build_dependency_lock(galaxy1, wheel=wheel)
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock.to_dict()))
    assert load_dependency_lock(path, galaxy1).sha256 == lock.sha256


def test_real_prerun_snapshot_closes_the_executable_surface() -> None:
    galaxy2 = Path(__file__).resolve().parents[1]
    # Historical freezes are immutable; revised code must fail closed against them.
    with pytest.raises(ValueError, match="changed after"):
        verify_project_snapshot(galaxy2 / "configs/project_snapshot_prerun_r1_2.json", galaxy2)
