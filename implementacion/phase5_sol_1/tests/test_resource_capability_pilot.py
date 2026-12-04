from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from neurodev_phase5sol1.resource_capability_pilot import (
    RESOURCE_CAPABILITY_SCHEMA,
    ResourceCapabilityConfig,
    load_resource_capability_config,
    preflight_resource_capability,
    run_resource_capability_pilot,
    write_resource_capability_artifact,
)
from neurodev_phase5sol1.resource_controls import ResourceControlKind


def _tiny_config() -> ResourceCapabilityConfig:
    return ResourceCapabilityConfig(
        pairs_per_split=2,
        batch_size=2,
        optimizer_updates=2,
        device="cpu",
    )


def _sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def test_preflight_closes_feasible_grid_without_observing_scores() -> None:
    preflight = preflight_resource_capability(_tiny_config())

    assert preflight["schema_version"] == RESOURCE_CAPABILITY_SCHEMA
    assert preflight["status"] == "FEASIBLE"
    assert preflight["stage"] == "PRE_OUTCOME_RESOURCE_MATCH"
    assert preflight["selection_uses_task_performance"] is False
    assert preflight["task_scores_observed"] is False
    assert "accuracy" not in json.dumps(preflight)
    matches = preflight["matches"]
    assert isinstance(matches, dict)
    parameter = matches["parameter_matched"]
    train_mac = matches["train_mac_matched"]
    assert parameter["candidate"]["architecture_id"] == "static_mlp_w96_d1_o2"
    assert train_mac["candidate"]["architecture_id"] == "static_mlp_w104_d1_o2"
    assert parameter["relative_error"] <= parameter["tolerance"] == 0.01
    assert train_mac["relative_error"] <= train_mac["tolerance"] == 0.05
    assert preflight["preflight_sha256"] == _sha256(
        {key: value for key, value in preflight.items() if key != "preflight_sha256"}
    )


def test_tiny_pilot_pairs_data_head_profiles_and_exact_work() -> None:
    artifact = run_resource_capability_pilot(seed=59701, config=_tiny_config())

    assert artifact["status"] == "PASS"
    assert artifact["results_observed"] is True
    assert artifact["matching_fixed_before_outcomes"] is True
    assert artifact["selection_uses_task_performance"] is False
    assert artifact["confirmatory_claims_allowed"] is False
    assert artifact["causal_claims_allowed"] is False
    assert artifact["superiority_claims_allowed"] is False
    assert artifact["artifact_payload_sha256"] == _sha256(
        {key: value for key, value in artifact.items() if key != "artifact_payload_sha256"}
    )
    dataset = artifact["dataset"]
    assert isinstance(dataset, dict)
    assert dataset["same_stream_for_every_condition"] is True
    assert len(dataset["training_stream_sha256"]) == 64
    assert len(dataset["probe_batch_sha256"]) == 64

    conditions = artifact["conditions"]
    assert isinstance(conditions, dict)
    assert set(conditions) == {kind.value for kind in ResourceControlKind}
    head_hashes = set()
    for result in conditions.values():
        assert result["work_receipt"]["is_exact"] is True
        assert result["finite_gradients"] is True
        assert len(result["resource_profile_sha256"]) == 64
        head_hashes.add(result["head_initial_sha256"])
    assert head_hashes == {artifact["shared_head"]["initial_sha256"]}

    target = conditions[ResourceControlKind.TARGET.value]["resource_profile"]
    sham = conditions[ResourceControlKind.NO_PRIMITIVES_RESOURCE_SHAM.value]["resource_profile"]
    for key in (
        "resident_parameters",
        "active_parameters",
        "training_macs_total",
        "probe_macs_total",
        "total_macs",
    ):
        assert target[key] == sham[key]

    parameter_match = artifact["preflight"]["matches"]["parameter_matched"]
    mac_match = artifact["preflight"]["matches"]["train_mac_matched"]
    assert (
        conditions[ResourceControlKind.STATIC_PARAMETER_MATCHED.value]["resource_profile"]
        == parameter_match["candidate_profile"]
    )
    assert (
        conditions[ResourceControlKind.STATIC_TRAIN_MAC_MATCHED.value]["resource_profile"]
        == mac_match["candidate_profile"]
    )


def test_pilot_is_deterministic_and_no_feasible_stops_before_training() -> None:
    first = run_resource_capability_pilot(seed=59702, config=_tiny_config())
    second = run_resource_capability_pilot(seed=59702, config=_tiny_config())
    assert first == second

    impossible = ResourceCapabilityConfig(
        pairs_per_split=1,
        batch_size=2,
        optimizer_updates=1,
        static_widths=(1,),
        static_depths=(1,),
        device="cpu",
    )
    artifact = run_resource_capability_pilot(seed=59703, config=impossible)
    assert artifact["status"] == "NO_FEASIBLE"
    assert artifact["results_observed"] is False
    assert artifact["conditions"] is None
    assert artifact["preflight"]["matches"] is None
    assert "tolerance=" in artifact["preflight"]["reason"]


def test_locked_config_and_exclusive_hash_checked_writer(tmp_path: Path) -> None:
    phase_root = Path(__file__).resolve().parents[1]
    config, seeds = load_resource_capability_config(
        phase_root / "configs" / "resource_capability_replication_v1.json"
    )
    assert seeds == (59701, 59702, 59703, 59704, 59705, 59706)
    assert config.device == "cuda"

    payload = run_resource_capability_pilot(seed=59701, config=_tiny_config())
    output = tmp_path / "pilot.json"
    write_resource_capability_artifact(output, payload)
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_resource_capability_artifact(output, payload)
    corrupted = dict(payload)
    corrupted["seed"] = 0
    with pytest.raises(ValueError, match="hash mismatch"):
        write_resource_capability_artifact(tmp_path / "corrupt.json", corrupted)


def test_operational_script_requires_ack_and_refuses_existing_artifacts(
    tmp_path: Path,
) -> None:
    phase_root = Path(__file__).resolve().parents[1]
    script = phase_root / "scripts" / "run_resource_capability_pilots.sh"
    environment = dict(os.environ)
    environment.pop("PHASE5SOL1_ACKNOWLEDGE", None)
    refused = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 64
    assert "Refusing to run" in refused.stderr

    output_root = tmp_path / "existing"
    output_root.mkdir()
    (output_root / "seed_59701.json").write_text("{}", encoding="utf-8")
    environment["PHASE5SOL1_ACKNOWLEDGE"] = "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
    environment["PHASE5SOL1_RESOURCE_OUTPUT_ROOT"] = str(output_root)
    no_overwrite = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert no_overwrite.returncode == 66
    assert "Refusing to overwrite" in no_overwrite.stderr
