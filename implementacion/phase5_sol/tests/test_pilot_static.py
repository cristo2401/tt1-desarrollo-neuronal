from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from neurodev_phase5sol import cli
from neurodev_phase5sol.arena import PrimitiveArena
from neurodev_phase5sol.io import verify_hashed_torch_bundle, write_json_atomic
from neurodev_phase5sol.pilot_static import (
    StaticArenaPilotConfig,
    StaticPilotCondition,
    build_static_arena_model,
    run_static_arena_pilot,
    static_symbolic_profile,
    summarize_static_arena_pilots,
)

SPLITS = ("train_discovery", "held_out_composition", "held_out_depth")


def test_fixed_retrospective_controls_match_the_amended_v12_resource_counts() -> None:
    arena = PrimitiveArena(samples_per_program=4)
    parameter_model, _ = build_static_arena_model(
        arena,
        StaticPilotCondition.STATIC_PARAM_MATCHED,
        seed=11,
        device=torch.device("cpu"),
    )
    compute_model, _ = build_static_arena_model(
        arena,
        StaticPilotCondition.STATIC_COMPUTE_MATCHED,
        seed=11,
        device=torch.device("cpu"),
    )
    parameter = static_symbolic_profile(parameter_model, 64)
    compute = static_symbolic_profile(compute_model, 64)

    assert parameter_model.depth == 4
    assert parameter_model.width == 120
    assert parameter["allocated_parameters"] == 73_682
    assert parameter["training_macs_per_step"] == 14_054_400
    assert parameter["parameter_mismatch_fraction"] == pytest.approx(0.0014500806366844625)
    assert compute_model.depth == 4
    assert compute_model.width == 512
    assert compute["allocated_parameters"] == 916_482
    assert compute["training_macs_per_step"] == 175_570_944
    assert compute["training_mac_mismatch_fraction"] == pytest.approx(
        0.02170700102055716
    )
    assert compute["sol_reference"] == {
        "revision": "CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12",
        "batch_size": 64,
        "allocated_parameters": 73_789,
        "forward_macs_per_step": 59_822_208,
        "training_macs_per_step": 179_466_624,
    }


def test_tiny_static_runner_writes_frozen_json_and_hashed_checkpoint(
    tmp_path: Path,
) -> None:
    output = tmp_path / "static.json"
    result = run_static_arena_pilot(
        seed=50991,
        condition=StaticPilotCondition.STATIC_PARAM_MATCHED,
        output_path=output,
        device=torch.device("cpu"),
        config=StaticArenaPilotConfig(
            steps=2,
            batch_size=16,
            evaluation_batch_size=512,
        ),
    )

    assert result["schema"] == "phase5-sol-static-arena-pilot-v1"
    assert result["status"] == "RETROSPECTIVE_CONTAMINATED_DISCOVERY"
    assert result["scientific_claims_allowed"] is False
    assert result["causal_claims_allowed"] is False
    assert result["confirmatory_claims_allowed"] is False
    assert result["selection"]["targets_or_scores_inspected_for_selection"] is False
    assert result["canonical_protocol"]["this_run_matches_canonical_protocol"] is False
    assert result["integrity"]["frozen_eval_unchanged"] is True
    assert result["integrity"]["new_external_data_loaded"] is False
    assert result["integrity"]["confirmatory_arena_created"] is False
    assert [row["step"] for row in result["curves"]["train_discovery"]] == [
        0.0,
        1.0,
        2.0,
    ]
    checkpoint = output.with_suffix(".pt")
    assert output.exists()
    assert checkpoint.exists()
    assert verify_hashed_torch_bundle(checkpoint)["checkpoint"] == "static.pt"


def test_static_summary_pairs_conditions_by_seed_and_excludes_sidecars(
    tmp_path: Path,
) -> None:
    for seed in (601, 602, 603):
        write_json_atomic(
            tmp_path / f"{seed}_param.json",
            _static_result(seed, StaticPilotCondition.STATIC_PARAM_MATCHED, 0.7),
        )
        write_json_atomic(
            tmp_path / f"{seed}_compute.json",
            _static_result(seed, StaticPilotCondition.STATIC_COMPUTE_MATCHED, 0.6),
        )
    (tmp_path / "ignored.pt.sha256.json").write_text("not-json", encoding="utf-8")
    output = tmp_path / "summary.json"

    summary = summarize_static_arena_pilots(tmp_path, output)

    assert json.loads(output.read_text(encoding="utf-8")) == summary
    assert summary["status"] == "RETROSPECTIVE_CONTAMINATED_DISCOVERY_SUMMARY"
    paired = summary["paired_comparison"]["auc"]["held_out_depth"]
    assert paired["n"] == 3
    assert paired["mean"] == pytest.approx(0.1)
    assert paired["power_status"] == "PILOT_UNDERPOWERED"
    assert [row["seed"] for row in paired["paired_deltas"]] == [601, 602, 603]


def test_pilot_static_cli_defaults_to_both_fixed_conditions_without_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_run(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"schema": "fake-static"}

    def fake_summary(root: Path, output: Path) -> dict[str, Any]:
        assert root == tmp_path / "runs"
        assert output == tmp_path / "summary.json"
        return {"schema": "fake-summary"}

    monkeypatch.setattr(cli, "run_static_arena_pilot", fake_run)
    monkeypatch.setattr(cli, "summarize_static_arena_pilots", fake_summary)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neurodev-phase5sol",
            "pilot-static-arena",
            "--seeds",
            "701,702",
            "--output-root",
            str(tmp_path / "runs"),
            "--device",
            "cpu",
            "--summary-output",
            str(tmp_path / "summary.json"),
        ],
    )

    cli.main()

    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "RETROSPECTIVE_CONTAMINATED_DISCOVERY_COMPLETE"
    assert printed["runs"] == 4
    assert printed["summary"] == {"schema": "fake-summary"}
    assert [(call["seed"], call["condition"]) for call in calls] == [
        (701, StaticPilotCondition.STATIC_PARAM_MATCHED),
        (701, StaticPilotCondition.STATIC_COMPUTE_MATCHED),
        (702, StaticPilotCondition.STATIC_PARAM_MATCHED),
        (702, StaticPilotCondition.STATIC_COMPUTE_MATCHED),
    ]
    assert all(call["device"] == torch.device("cpu") for call in calls)


def _static_result(
    seed: int, condition: StaticPilotCondition, score: float
) -> dict[str, Any]:
    state_hash = f"{seed:064x}"[-64:]
    return {
        "schema": "phase5-sol-static-arena-pilot-v1",
        "status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
        "scientific_claims_allowed": False,
        "causal_claims_allowed": False,
        "confirmatory_claims_allowed": False,
        "seed": seed,
        "condition": condition.value,
        "selection": {
            "targets_or_scores_inspected_for_selection": False,
        },
        "curves": {
            split: [
                {"step": 0.0, "score": 0.5},
                {"step": 240.0, "score": score},
            ]
            for split in SPLITS
        },
        "auc": {split: score for split in SPLITS},
        "integrity": {
            "model_hash_before_frozen_eval": state_hash,
            "model_hash_after_frozen_eval": state_hash,
            "frozen_eval_unchanged": True,
        },
    }
