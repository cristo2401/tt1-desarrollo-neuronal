from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from neurodev_phase5sol1.memory_analysis import (
    MemoryAnalysisError,
    _canonical_hash,
    analyze_memory_pilots,
    load_locked_memory_design,
)
from neurodev_phase5sol1.memory_pilot import MemoryCondition, MemoryPilotConfig, run_memory_pilot


def _write_grid(root: Path, seeds: tuple[int, ...] = (41, 42)) -> None:
    config = MemoryPilotConfig(
        pairs=1,
        batch_size=2,
        acquisition_updates=1,
        recovery_updates=1,
        evaluation_interval=1,
    )
    template_by_seed: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        template_by_seed[seed] = run_memory_pilot(
            seed=seed,
            condition=MemoryCondition.EPISODIC,
            device="cpu",
            config=config,
        )
        for condition in MemoryCondition:
            payload = copy.deepcopy(template_by_seed[seed])
            payload["condition"] = condition.value
            payload["artifact_payload_sha256"] = ""
            without_hash = dict(payload)
            del without_hash["artifact_payload_sha256"]
            payload["artifact_payload_sha256"] = _canonical_hash(without_hash)
            path = root / f"seed_{seed}__{condition.value}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")


def test_memory_analysis_is_balanced_paired_and_deterministic(tmp_path: Path) -> None:
    _write_grid(tmp_path)
    first = analyze_memory_pilots(
        tmp_path,
        bootstrap_replicates=100,
        bootstrap_seed=9,
        expected_seeds=(41, 42),
    )
    second = analyze_memory_pilots(
        tmp_path,
        bootstrap_replicates=100,
        bootstrap_seed=9,
        expected_seeds=(41, 42),
    )
    assert first == second
    assert first["observed_runs"] == first["expected_runs"] == 8
    assert first["statistical_unit"] == "SEED"
    assert first["confirmatory_claims_allowed"] is False
    assert first["design_completeness_established"] is True
    assert first["design_status"] == "LOCKED_EXPECTED_SEEDS_COMPLETE"
    inheritance = first["inheritance_contrast"]
    assert inheritance["metric"] == "recovery.paired_auc_delta"
    assert inheritance["summary"]["paired_by"] == "SEED"
    assert first["decision_gate"]["status"] == "UNDERPOWERED"
    assert first["decision_gate"]["all_criteria_passed"] is False


def test_memory_analysis_rejects_incomplete_grid(tmp_path: Path) -> None:
    _write_grid(tmp_path, seeds=(41,))
    (tmp_path / "seed_41__NO_MEMORY.json").unlink()
    with pytest.raises(MemoryAnalysisError, match="incomplete"):
        analyze_memory_pilots(tmp_path, bootstrap_replicates=100)


def test_memory_analysis_rejects_missing_locked_seed(tmp_path: Path) -> None:
    _write_grid(tmp_path, seeds=(41,))
    with pytest.raises(MemoryAnalysisError, match="locked design"):
        analyze_memory_pilots(
            tmp_path,
            bootstrap_replicates=100,
            expected_seeds=(41, 42),
        )


def test_memory_analysis_writes_hashed_output(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write_grid(runs)
    output = tmp_path / "analysis.json"
    payload = analyze_memory_pilots(runs, output_path=output, bootstrap_replicates=100)
    assert output.exists()
    assert len(payload["analysis_payload_sha256"]) == 64


def _rewrite_artifact(path: Path, mutate: Any) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    payload.pop("artifact_payload_sha256")
    payload["artifact_payload_sha256"] = _canonical_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_memory_gate_bootstraps_recovery_delta_and_can_pass(tmp_path: Path) -> None:
    seeds = tuple(range(41, 47))
    _write_grid(tmp_path, seeds=seeds)
    for seed in seeds:
        episodic = tmp_path / f"seed_{seed}__EPISODIC.json"

        def improve(payload: dict[str, Any]) -> None:
            payload["frozen_accuracy"] = 0.9
            payload["recovery"]["inherited_auc"] = 0.9
            payload["recovery"]["reset_auc"] = 0.5
            payload["recovery"]["paired_auc_delta"] = 0.4

        _rewrite_artifact(episodic, improve)
        for condition in (
            MemoryCondition.STATELESS,
            MemoryCondition.SHUFFLED_STATE,
            MemoryCondition.NO_MEMORY,
        ):
            control = tmp_path / f"seed_{seed}__{condition.value}.json"
            _rewrite_artifact(
                control,
                lambda payload: payload.__setitem__("frozen_accuracy", 0.5),
            )

    result = analyze_memory_pilots(
        tmp_path,
        bootstrap_replicates=100,
        bootstrap_seed=99,
        expected_seeds=seeds,
    )
    assert result["inheritance_contrast"]["summary"]["ci95_low"] > 0.0
    assert result["decision_gate"]["status"] == "PASSED"
    assert result["decision_gate"]["all_criteria_passed"] is True


def test_memory_analysis_rejects_non_reconstructible_recovery_delta(tmp_path: Path) -> None:
    _write_grid(tmp_path, seeds=(41,))
    target = tmp_path / "seed_41__EPISODIC.json"
    _rewrite_artifact(
        target,
        lambda payload: payload["recovery"].__setitem__("paired_auc_delta", 0.123),
    )
    with pytest.raises(MemoryAnalysisError, match="not reconstructible"):
        analyze_memory_pilots(tmp_path, bootstrap_replicates=100)


def test_locked_memory_manifest_is_self_hashed_and_canonical(tmp_path: Path) -> None:
    phase_root = Path(__file__).resolve().parents[1]
    manifest = phase_root / "configs" / "memory_replication_v1.json"
    design = load_locked_memory_design(manifest)
    assert design.seeds == tuple(range(59_301, 59_313))
    assert design.pilot_config == MemoryPilotConfig()
    assert design.snapshot_path == phase_root / "configs" / "project_snapshot_prerun_v1.json"
    assert design.snapshot_tree_sha256 is None

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["locked_replication_seeds"][0] = 1
    tampered = tmp_path / "memory.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(MemoryAnalysisError, match="manifest payload hash mismatch"):
        load_locked_memory_design(tampered)
