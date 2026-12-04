from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from neurodev_phase5sol import cli
from neurodev_phase5sol.analysis_resource import analyze_resource_controls
from neurodev_phase5sol.arena import PrimitiveArena
from neurodev_phase5sol.checkpoint import model_state_sha256
from neurodev_phase5sol.io import write_hashed_torch_bundle, write_json_atomic

SEEDS = (50_901, 50_902, 50_903, 50_904, 50_905, 50_906)
STATIC_CONDITIONS = ("STATIC_PARAM_MATCHED", "STATIC_COMPUTE_MATCHED")
SPLITS = ("train_discovery", "held_out_composition", "held_out_depth")
STEPS = (0.0, 60.0, 120.0, 240.0)


def test_resource_analysis_validates_artifacts_and_is_deterministic_json(
    tmp_path: Path,
) -> None:
    sol_root, static_root = _write_complete_fixture(tmp_path)
    output = tmp_path / "analysis.json"

    first = analyze_resource_controls(
        sol_root,
        static_root,
        output_path=output,
        bootstrap_resamples=200,
        bootstrap_seed=77,
    )
    second = analyze_resource_controls(
        sol_root,
        static_root,
        bootstrap_resamples=200,
        bootstrap_seed=77,
    )

    assert first == second
    assert json.loads(output.read_text(encoding="utf-8")) == first
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    assert first["status"] == "RETROSPECTIVE_CONTAMINATED_DESCRIPTIVE_ONLY"
    assert first["posthoc_amendment"] is True
    assert first["retrospective_contaminated"] is True
    assert first["descriptive_only"] is True
    assert first["causal_claims_allowed"] is False
    assert first["confirmatory"] is False
    assert first["significance_testing_performed"] is False
    protocol = first["paired_protocol"]
    assert protocol["seeds"] == list(SEEDS)
    assert protocol["checkpoints"] == list(STEPS)
    certificate = protocol["training_order_certificate"]
    assert certificate["reconstructed_from_locked_runner_not_recorded_during_run"] is True
    assert certificate["same_sequence_used_by_all_conditions_for_each_seed"] is True
    assert len(certificate["certificate_sha256"]) == 64
    assert certificate["sequences"]["50901"]["examples"] == 15_360
    assert certificate["sequences"]["50901"]["complete_dataset_passes"] == 48
    arena = first["arena_contract"]
    assert arena["dataset_hashes_logged_directly_in_original_run_json"] is False
    assert arena["dataset_hashes_reconstructed_without_training"] is True
    assert set(arena["dataset_manifests"]) == set(SPLITS)
    assert all(
        len(payload["dataset_spec_hash"]) == 64
        for payload in arena["dataset_manifests"].values()
    )
    resources = first["resources"]
    assert resources["conditions"]["SOL_FULL_T2"]["training_macs_per_step"] == 179_466_624
    assert resources["conditions"]["STATIC_PARAM_MATCHED"]["allocated_parameters"] == 73_682
    assert resources["conditions"]["STATIC_COMPUTE_MATCHED"][
        "training_macs_per_step"
    ] == 175_570_944
    assert resources["ratios_to_sol"]["STATIC_COMPUTE_MATCHED"][
        "absolute_training_mac_mismatch_fraction"
    ] == pytest.approx(0.021706988815926018)
    comparison = first["paired_comparisons"][
        "SOL_FULL_T2_minus_STATIC_PARAM_MATCHED"
    ]["endpoint"]["held_out_composition"]
    assert comparison["n"] == 6
    assert comparison["mean"] == pytest.approx(0.1)
    assert comparison["median"] == pytest.approx(0.1)
    assert comparison["sd"] == pytest.approx(0.0, abs=1.0e-15)
    assert comparison["positive_fraction"] == 1.0
    assert comparison["bootstrap_mean_95_ci"]["lower"] == pytest.approx(0.1)
    assert comparison["significance_interpretation_allowed"] is False
    assert len(first["integrity"]["input_files"]) == 18
    assert first["integrity"]["all_checkpoint_sidecars_valid"] is True


def test_resource_analysis_rejects_missing_seed_and_protocol_drift(tmp_path: Path) -> None:
    missing_root = tmp_path / "missing"
    sol_root, static_root = _write_complete_fixture(
        missing_root,
        skip=(50_906, "STATIC_COMPUTE_MATCHED"),
    )
    with pytest.raises(ValueError, match="six canonical seeds"):
        analyze_resource_controls(sol_root, static_root, bootstrap_resamples=10)

    drift_root = tmp_path / "drift"
    sol_root, static_root = _write_complete_fixture(drift_root)
    path = static_root / "50901_STATIC_PARAM_MATCHED.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["curves"]["train_discovery"][1]["step"] = 61.0
    write_json_atomic(path, payload)
    with pytest.raises(ValueError, match="checkpoint schedule"):
        analyze_resource_controls(sol_root, static_root, bootstrap_resamples=10)


def test_resource_analysis_rejects_corrupted_checkpoint_sidecar(tmp_path: Path) -> None:
    sol_root, static_root = _write_complete_fixture(tmp_path)
    checkpoint = static_root / "50901_STATIC_PARAM_MATCHED.pt"
    sidecar = checkpoint.with_suffix(".pt.sha256.json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["sha256"] = "0" * 64
    write_json_atomic(sidecar, payload)

    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        analyze_resource_controls(sol_root, static_root, bootstrap_resamples=10)


def test_analyze_resource_controls_cli_forwards_closed_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed: dict[str, Any] = {}

    def fake_analysis(
        sol_root: Path,
        static_root: Path,
        *,
        output_path: Path,
        bootstrap_resamples: int,
        bootstrap_seed: int,
    ) -> dict[str, Any]:
        observed.update(
            {
                "sol_root": sol_root,
                "static_root": static_root,
                "output_path": output_path,
                "bootstrap_resamples": bootstrap_resamples,
                "bootstrap_seed": bootstrap_seed,
            }
        )
        return {"schema": "fake-resource-analysis"}

    monkeypatch.setattr(cli, "analyze_resource_controls", fake_analysis)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neurodev-phase5sol",
            "analyze-resource-controls",
            "--sol-root",
            str(tmp_path / "sol"),
            "--static-root",
            str(tmp_path / "static"),
            "--output",
            str(tmp_path / "analysis.json"),
            "--bootstrap-resamples",
            "50",
            "--bootstrap-seed",
            "123",
        ],
    )

    cli.main()

    assert json.loads(capsys.readouterr().out) == {"schema": "fake-resource-analysis"}
    assert observed == {
        "sol_root": tmp_path / "sol",
        "static_root": tmp_path / "static",
        "output_path": tmp_path / "analysis.json",
        "bootstrap_resamples": 50,
        "bootstrap_seed": 123,
    }


def _write_complete_fixture(
    root: Path,
    *,
    skip: tuple[int, str] | None = None,
) -> tuple[Path, Path]:
    sol_root = root / "sol"
    static_root = root / "static"
    sol_root.mkdir(parents=True)
    static_root.mkdir(parents=True)
    audit = PrimitiveArena().audit().to_dict()
    for seed in SEEDS:
        _write_run(sol_root, seed, "SOL_FULL_T2", 0.8, audit)
        for condition, score in (
            ("STATIC_PARAM_MATCHED", 0.7),
            ("STATIC_COMPUTE_MATCHED", 0.6),
        ):
            if skip == (seed, condition):
                continue
            _write_run(static_root, seed, condition, score, audit)
    return sol_root, static_root


def _write_run(
    root: Path,
    seed: int,
    condition: str,
    score: float,
    audit: dict[str, object],
) -> None:
    path = root / f"{seed}_{condition}.json"
    torch.manual_seed(seed + len(condition))
    model = torch.nn.Linear(2, 2)
    state_hash = model_state_sha256(model)
    curves = {
        split: [{"step": step, "score": score} for step in STEPS]
        for split in SPLITS
    }
    auc = {split: score for split in SPLITS}
    common: dict[str, Any] = {
        "seed": seed,
        "condition": condition,
        "config": {"steps": 240, "batch_size": 64},
        "scientific_claims_allowed": False,
        "arena_audit": audit,
        "curves": curves,
        "auc": auc,
        "integrity": {
            "model_hash_before_frozen_eval": state_hash,
            "model_hash_after_frozen_eval": state_hash,
            "frozen_eval_unchanged": True,
            "legacy_data_loaded": False,
            "legacy_validation_or_test_loaded": False,
            "new_external_data_loaded": False,
            "confirmatory_arena_created": False,
            "memory_writes": 0,
        },
    }
    arena_hash = str(audit["arena_spec_hash"])
    if condition == "SOL_FULL_T2":
        payload = {
            **common,
            "schema": "phase5-sol-arena-pilot-v1",
            "status": "TECHNICAL_DISCOVERY_ONLY",
            "parameters": {"total": 73_789, "trainable": 73_789},
        }
        checkpoint_schema = "phase5-sol-arena-pilot-checkpoint-v1"
    else:
        parameter = condition == "STATIC_PARAM_MATCHED"
        parameters = 73_682 if parameter else 916_482
        forward = 4_684_800 if parameter else 58_523_648
        training = 14_054_400 if parameter else 175_570_944
        width = 120 if parameter else 512
        payload = {
            **common,
            "schema": "phase5-sol-static-arena-pilot-v1",
            "status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
            "causal_claims_allowed": False,
            "confirmatory_claims_allowed": False,
            "canonical_protocol": {
                "steps": 240,
                "batch_size": 64,
                "checkpoints": [0, 60, 120, 240],
                "optimizer": "AdamW",
                "learning_rate": 7.0e-4,
                "weight_decay": 8.0e-5,
                "gradient_clip": 3.0,
                "this_run_matches_canonical_protocol": True,
            },
            "selection": {
                "depth": 4,
                "width": width,
                "targets_or_scores_inspected_for_selection": False,
            },
            "parameters": {"total": parameters, "trainable": parameters},
            "symbolic_resource_profile": {
                "allocated_parameters": parameters,
                "trainable_parameters": parameters,
                "batch_size": 64,
                "forward_macs_per_step": forward,
                "differentiable_forward_macs_per_step": forward,
                "training_macs_per_step": training,
                "selection_uses_performance": False,
                "sol_reference": {
                    "allocated_parameters": 73_789,
                    "forward_macs_per_step": 59_822_208,
                    "training_macs_per_step": 179_466_624,
                },
            },
        }
        checkpoint_schema = "phase5-sol-static-arena-pilot-checkpoint-v1"
    write_json_atomic(path, payload)
    checkpoint_payload: dict[str, Any] = {
        "schema": checkpoint_schema,
        "seed": seed,
        "condition": condition,
        "model_state_dict": model.state_dict(),
        "arena_spec_hash": arena_hash,
    }
    if condition != "SOL_FULL_T2":
        checkpoint_payload["model_state_sha256"] = state_hash
    write_hashed_torch_bundle(path.with_suffix(".pt"), checkpoint_payload)
