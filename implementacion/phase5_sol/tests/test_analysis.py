from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from neurodev_phase5sol.analysis import analyze_discovery_pilots
from neurodev_phase5sol.cli import main
from neurodev_phase5sol.io import write_json_atomic

CONDITIONS = ("SOL_FULL_T2", "SOL_T1", "SOL_NO_PATTERN_SHAM")
SPLITS = ("train_discovery", "held_out_composition", "held_out_depth")


def test_arena_analysis_is_paired_deterministic_atomic_and_json_primitive(
    tmp_path: Path,
) -> None:
    for seed in (101, 102, 103):
        for condition in CONDITIONS:
            _write_arena(tmp_path, seed, condition)
    (tmp_path / "ignored.pt.sha256.json").write_text("not JSON", encoding="utf-8")

    first = analyze_discovery_pilots(
        tmp_path,
        output_path=tmp_path / "analysis.json",
        bootstrap_resamples=200,
        bootstrap_seed=77,
    )
    second = analyze_discovery_pilots(
        tmp_path,
        bootstrap_resamples=200,
        bootstrap_seed=77,
    )

    assert first == second
    assert json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8")) == first
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    assert first["status"] == "PILOT_DISCOVERY_ONLY_NOT_CONFIRMATORY"
    assert first["scientific_claims_allowed"] is False
    assert first["ignored_sidecar_json_files"] == 1
    assert first["modal"]["status"] == "NOT_AVAILABLE"
    comparison = first["arena"]["paired_comparisons"]["SOL_FULL_T2_minus_SOL_T1"]
    delta = comparison["auc"]["held_out_composition"]
    assert delta["n"] == 3
    assert delta["power_status"] == "PILOT_UNDERPOWERED"
    assert delta["mean"] == pytest.approx(0.1)
    assert delta["positive_fraction"] == 1.0
    assert [row["seed"] for row in delta["paired_deltas"]] == [101, 102, 103]
    assert first["arena"]["conditions"]["SOL_FULL_T2"]["endpoint"][
        "held_out_depth"
    ]["n"] == 3


def test_modal_analysis_summarizes_optional_metrics_and_paired_deltas(
    tmp_path: Path,
) -> None:
    for seed in (201, 202, 203):
        for condition in CONDITIONS:
            _write_arena(tmp_path, seed, condition)
            _write_modal(tmp_path, seed, condition)

    result = analyze_discovery_pilots(
        tmp_path,
        bootstrap_resamples=100,
        bootstrap_seed=31,
    )
    modal = result["modal"]
    assert modal["status"] == "DESCRIPTIVE_DISCOVERY_ONLY"
    assert modal["schema_validation"] == "PRUDENTIAL_MODAL_V1_EXTRAS_ALLOWED"
    full_metrics = modal["conditions"]["SOL_FULL_T2"]["metrics"]
    assert "A_initial/train_discovery" in full_metrics["adaptation"]
    assert "A_after_B/absolute_delta" in full_metrics["retention"]
    assert "absolute_recovery" in full_metrics["recovery"]
    recovery = modal["paired_comparisons"]["SOL_FULL_T2_minus_SOL_T1"]["metrics"][
        "recovery"
    ]["absolute_recovery"]
    assert recovery["mean"] == pytest.approx(0.1)
    assert recovery["power_status"] == "PILOT_UNDERPOWERED"
    optional = modal["conditions"]["SOL_FULL_T2"]["metrics"]["recovery"][
        "fraction_of_gap_recovered"
    ]
    assert optional["n"] == 2
    assert optional["missing_seeds"] == [202]
    probes = modal["mechanism_probes"]
    assert probes["status"] == "DESCRIPTIVE_INTERNAL_DIAGNOSTIC_ONLY"
    assert probes["causal_claims_allowed"] is False
    assert probes["interpretation_contract"][
        "forced_t1_is_not_a_cross_model_causal_effect"
    ] is True
    full_probe = probes["conditions"]["SOL_FULL_T2"]["metrics"][
        "grid_relation/train_discovery/pattern_accuracy_delta"
    ]
    assert full_probe["n"] == 3
    assert full_probe["mean"] == pytest.approx(0.11)
    assert full_probe["bootstrap_mean_95_ci"]["lower"] is not None
    assert full_probe["null_imputed"] is False
    t1_null_probe = probes["conditions"]["SOL_T1"]["metrics"][
        "grid_relation/train_discovery/t2_minus_t1_accuracy"
    ]
    assert t1_null_probe["n"] == 0
    assert t1_null_probe["mean"] is None
    assert t1_null_probe["missing_or_null_seeds"] == [201, 202, 203]
    highlights = probes["full_t2_highlights"]
    assert set(highlights) >= {
        "pattern_accuracy_delta",
        "pattern_only_accuracy",
        "t2_minus_t1_accuracy",
        "t2_minus_t1_decision_flip_fraction",
        "t2_minus_t1_mean_abs_logit_delta",
    }
    assert "grid_relation/train_discovery" in highlights[
        "t2_minus_t1_mean_abs_logit_delta"
    ]["by_family_split"]
    paired_probe = probes["paired_between_model_conditions"][
        "SOL_FULL_T2_minus_SOL_NO_PATTERN_SHAM"
    ]["metrics"]["grid_relation/train_discovery/pattern_only_accuracy"]
    assert paired_probe["mean"] == pytest.approx(0.2)


def test_analysis_rejects_changed_frozen_hash_and_unbalanced_seeds(
    tmp_path: Path,
) -> None:
    for condition in CONDITIONS:
        payload = _arena_payload(301, condition)
        if condition == "SOL_FULL_T2":
            payload["integrity"]["model_hash_after_frozen_eval"] = "9" * 64
        write_json_atomic(tmp_path / f"301_{condition}.json", payload)
    with pytest.raises(ValueError, match="frozen arena evaluation changed"):
        analyze_discovery_pilots(tmp_path, bootstrap_resamples=10)

    clean = tmp_path / "clean"
    clean.mkdir()
    for condition in CONDITIONS:
        _write_arena(clean, 401, condition)
    _write_arena(clean, 402, "SOL_FULL_T2")
    with pytest.raises(ValueError, match="same seeds"):
        analyze_discovery_pilots(clean, bootstrap_resamples=10)


def test_analyze_discovery_cli_writes_the_integrated_atomic_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs = tmp_path / "canonical" / "runs"
    runs.mkdir(parents=True)
    for seed in (501, 502, 503):
        for condition in CONDITIONS:
            _write_arena(runs, seed, condition)
    output = tmp_path / "canonical" / "analysis" / "discovery.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neurodev-phase5sol",
            "analyze-discovery",
            "--root",
            str(runs),
            "--output",
            str(output),
            "--bootstrap-resamples",
            "50",
            "--bootstrap-seed",
            "1234",
        ],
    )

    main()

    printed = json.loads(capsys.readouterr().out)
    written = json.loads(output.read_text(encoding="utf-8"))
    assert printed == written
    assert written["schema"] == "phase5-sol-discovery-analysis-v1"
    assert written["analysis_config"]["bootstrap_resamples"] == 50
    assert written["analysis_config"]["bootstrap_seed"] == 1234
    assert written["arena"]["runs"] == 9


def _write_arena(root: Path, seed: int, condition: str) -> None:
    write_json_atomic(root / f"arena_{seed}_{condition}.json", _arena_payload(seed, condition))


def _arena_payload(seed: int, condition: str) -> dict[str, Any]:
    offset = {
        "SOL_FULL_T2": 0.1,
        "SOL_T1": 0.0,
        "SOL_NO_PATTERN_SHAM": -0.1,
    }[condition]
    model_hash = f"{seed:064x}"[-64:]
    return {
        "schema": "phase5-sol-arena-pilot-v1",
        "status": "TECHNICAL_DISCOVERY_ONLY",
        "scientific_claims_allowed": False,
        "seed": seed,
        "condition": condition,
        "config": {"steps": 10, "batch_size": 8},
        "arena_audit": {
            "arena_spec_hash": "a" * 64,
            "confirmatory_test_created": False,
            "zero_graph_overlap": True,
        },
        "architecture": {
            "recycler": {"algebra_blueprint_hash": "b" * 64},
        },
        "curves": {
            split: [
                {"step": 0.0, "score": 0.4},
                {"step": 10.0, "score": 0.6 + offset},
            ]
            for split in SPLITS
        },
        "auc": {split: 0.5 + offset for split in SPLITS},
        "integrity": {
            "model_hash_before_frozen_eval": model_hash,
            "model_hash_after_frozen_eval": model_hash,
            "frozen_eval_unchanged": True,
            "legacy_data_loaded": False,
            "legacy_validation_or_test_loaded": False,
            "new_external_data_loaded": False,
            "confirmatory_arena_created": False,
            "memory_writes": 0,
        },
    }


def _write_modal(root: Path, seed: int, condition: str) -> None:
    offset = {
        "SOL_FULL_T2": 0.1,
        "SOL_T1": 0.0,
        "SOL_NO_PATTERN_SHAM": -0.1,
    }[condition]
    model_hash = f"{seed + 1000:064x}"[-64:]
    fraction = None if seed == 202 else 0.5 + offset
    checks = [
        {
            "context": "boundary:initial",
            "model_hash_before": model_hash,
            "model_hash_after": model_hash,
            "unchanged": True,
            "memory_writes": 0,
        },
        {
            "context": "mechanism_probe_matrix",
            "model_hash_before": model_hash,
            "model_hash_after": model_hash,
            "unchanged": True,
            "memory_writes": 0,
            "recycler_iterations_restored": True,
        },
    ]
    forced_t1 = None if condition == "SOL_T1" else 0.02 + offset
    payload: dict[str, Any] = {
        "schema": "phase5-sol-modal-pilot-v1",
        "status": "TECHNICAL_DISCOVERY_ONLY",
        "scientific_claims_allowed": False,
        "seed": seed,
        "condition": condition,
        "config": {"steps_per_stage": 10},
        "schedule": {"order": ["A", "B", "C", "A"]},
        "arena_spec_hash": "c" * 64,
        "metrics": {
            "adaptation_auc": {
                "A_initial": {"train_discovery": 0.5 + offset},
            },
            "retention": {
                "A_after_B": {
                    "reference_accuracy": 0.7,
                    "observed_accuracy": 0.6 + offset,
                    "absolute_delta": -0.1 + offset,
                    "retention_ratio": 0.8 + offset,
                }
            },
            "recovery": {
                "absolute_recovery": 0.2 + offset,
                "fraction_of_gap_recovered": fraction,
            },
        },
        "mechanism_probes": {
            "grid_relation": {
                "train_discovery": {
                    "main_accuracy": 0.7 + offset,
                    "pattern_ablated_accuracy": 0.69,
                    "pattern_accuracy_delta": 0.01 + offset,
                    "pattern_decision_flip_fraction": 0.03 + offset,
                    "pattern_mean_abs_logit_delta": 0.2 + offset,
                    "pattern_only_accuracy": 0.6 + offset,
                    "t1_accuracy": None if condition == "SOL_T1" else 0.65,
                    "t2_minus_t1_accuracy": forced_t1,
                    "t1_decision_flip_fraction": forced_t1,
                    "t1_mean_abs_logit_delta": forced_t1,
                }
            },
            "temporal_order": {
                "held_out_depth": {
                    "pattern_accuracy_delta": -0.02 + offset,
                    "pattern_only_accuracy": 0.4 + offset,
                    "t2_minus_t1_accuracy": forced_t1,
                    "t1_decision_flip_fraction": forced_t1,
                    "t1_mean_abs_logit_delta": forced_t1,
                }
            },
        },
        "integrity": {
            "all_frozen_evaluations_unchanged": True,
            "frozen_evaluation_checks": checks,
            "training_memory_writes": 0,
            "evaluation_memory_writes": 0,
            "final_model_hash": model_hash,
            "legacy_data_loaded": False,
            "legacy_validation_or_test_loaded": False,
            "new_external_data_loaded": False,
            "confirmatory_arena_created": False,
        },
    }
    write_json_atomic(root / f"modal_{seed}_{condition}.json", payload)
