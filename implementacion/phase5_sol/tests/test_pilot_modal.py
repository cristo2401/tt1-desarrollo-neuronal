from __future__ import annotations

import json
from itertools import pairwise

import pytest
import torch

from neurodev_phase5sol.arena import ArenaSplit
from neurodev_phase5sol.arena_modal import ModalFamily, ModalPrimitiveArena
from neurodev_phase5sol.checkpoint import model_state_sha256
from neurodev_phase5sol.pilot import PilotCondition
from neurodev_phase5sol.pilot_modal import (
    ModalPilotConfig,
    build_modal_pilot_model,
    run_modal_pilot,
)


@pytest.mark.parametrize("condition", tuple(PilotCondition))
def test_modal_models_use_the_exact_pilot_conditions(condition: PilotCondition) -> None:
    arena = ModalPrimitiveArena(pairs_per_template=1)
    first = build_modal_pilot_model(
        arena,
        condition,
        seed=701,
        device=torch.device("cpu"),
    )
    second = build_modal_pilot_model(
        arena,
        condition,
        seed=701,
        device=torch.device("cpu"),
    )
    assert model_state_sha256(first) == model_state_sha256(second)
    assert set(first.interface_specs) == {
        arena.interface(family).key for family in ModalFamily
    }
    expected_iterations = 1 if condition is PilotCondition.SOL_T1 else 2
    assert first.recycler.iterations == expected_iterations
    if condition is PilotCondition.SOL_NO_PATTERN_SHAM:
        assert all(
            not gate.requires_grad and float(torch.sigmoid(gate)) < 1.0e-12
            for gate in first.pattern_fusion_gates.values()
        )
    else:
        assert all(gate.requires_grad for gate in first.pattern_fusion_gates.values())


@pytest.mark.parametrize(
    "overrides",
    (
        {"steps_per_stage": 0},
        {"batch_size": 0},
        {"evaluation_points_per_stage": 0},
        {"arena_pairs_per_template": 0},
        {"pattern_learning_rate": float("inf")},
        {"gradient_clip": 0.0},
    ),
)
def test_modal_pilot_config_rejects_invalid_values(
    overrides: dict[str, int | float],
) -> None:
    with pytest.raises(ValueError):
        ModalPilotConfig(**overrides)  # type: ignore[arg-type]


def test_tiny_cpu_modal_pilot_is_continuous_frozen_and_json_primitive() -> None:
    config = ModalPilotConfig(
        steps_per_stage=1,
        batch_size=8,
        evaluation_batch_size=128,
        evaluation_points_per_stage=1,
        arena_pairs_per_template=1,
    )
    result = run_modal_pilot(
        seed=50_933,
        condition=PilotCondition.SOL_FULL_T2,
        device=torch.device("cpu"),
        config=config,
    )
    assert result["schema"] == "phase5-sol-modal-pilot-v1"
    assert result["status"] == "TECHNICAL_DISCOVERY_ONLY"
    assert result["scientific_claims_allowed"] is False
    assert result["condition"] == PilotCondition.SOL_FULL_T2.value
    assert result["schedule"]["family_order"] == [
        ModalFamily.GRID_RELATION.value,
        ModalFamily.TEMPORAL_ORDER.value,
        ModalFamily.DISTANT_BINDING.value,
        ModalFamily.GRID_RELATION.value,
    ]
    assert result["schedule"]["exact_a_revisit"] is True
    assert result["schedule"]["confirmatory_test"] is False

    reports = result["stage_reports"]
    assert [report["label"] for report in reports] == [
        "A_initial",
        "B_interference",
        "C_interference",
        "A_return",
    ]
    assert all(report["updates"] == 1 for report in reports)
    assert [report["global_step_after"] for report in reports] == [1, 2, 3, 4]
    for previous, following in pairwise(reports):
        assert (
            previous["model_hash_after_training"]
            == following["model_hash_before_training"]
        )

    curves = result["curves"]
    adaptation = result["metrics"]["adaptation_auc"]
    for label in ("A_initial", "B_interference", "C_interference", "A_return"):
        for split in ArenaSplit:
            rows = curves[label][split.value]
            assert [row["stage_step"] for row in rows] == [0.0, 1.0]
            assert 0.0 <= adaptation[label][split.value] <= 1.0
    retention = result["metrics"]["retention"]
    assert set(retention) == {"A_after_B", "A_after_C", "B_after_C"}
    recovery = result["metrics"]["recovery"]
    assert 0.0 <= recovery["A_return_auc"] <= 1.0
    probes = result["mechanism_probes"]
    for family in ModalFamily:
        for split in ArenaSplit:
            probe = probes[family.value][split.value]
            assert 0.0 <= probe["main_accuracy"] <= 1.0
            assert 0.0 <= probe["pre_recycler_accuracy"] <= 1.0
            assert 0.0 <= probe["unit_correction_accuracy"] <= 1.0
            assert 0.0 <= probe["pattern_only_accuracy"] <= 1.0
            assert 0.0 <= probe["pattern_decision_flip_fraction"] <= 1.0

    boundaries = result["boundary_evaluations"]
    assert set(boundaries) == {
        "initial",
        "after_A_initial",
        "after_B_interference",
        "after_C_interference",
        "after_A_return",
    }
    for boundary in boundaries.values():
        assert set(boundary) == {family.value for family in ModalFamily}
        assert all(
            set(family_scores) == {split.value for split in ArenaSplit}
            for family_scores in boundary.values()
        )

    integrity = result["integrity"]
    assert integrity["all_frozen_evaluations_unchanged"] is True
    assert integrity["training_memory_writes"] == 0
    assert integrity["evaluation_memory_writes"] == 0
    assert integrity["residual_memory_occupied"] == 0
    assert integrity["legacy_data_loaded"] is False
    assert integrity["legacy_validation_or_test_loaded"] is False
    assert integrity["new_external_data_loaded"] is False
    assert integrity["confirmatory_arena_created"] is False
    assert integrity["artifacts_written"] is False
    assert all(
        check["model_hash_before"] == check["model_hash_after"]
        and check["unchanged"] is True
        and check["memory_writes"] == 0
        for check in integrity["frozen_evaluation_checks"]
    )
    encoded = json.dumps(result, sort_keys=True, allow_nan=False)
    assert json.loads(encoded) == result


def test_tiny_runner_metrics_and_hashes_are_deterministic_on_cpu() -> None:
    config = ModalPilotConfig(
        steps_per_stage=1,
        batch_size=16,
        evaluation_batch_size=256,
        evaluation_points_per_stage=1,
        arena_pairs_per_template=1,
    )
    first = run_modal_pilot(
        seed=8_117,
        condition=PilotCondition.SOL_T1,
        device=torch.device("cpu"),
        config=config,
    )
    second = run_modal_pilot(
        seed=8_117,
        condition=PilotCondition.SOL_T1,
        device=torch.device("cpu"),
        config=config,
    )
    assert first["arena_spec_hash"] == second["arena_spec_hash"]
    assert first["dataset_hashes"] == second["dataset_hashes"]
    assert first["curves"] == second["curves"]
    assert first["metrics"] == second["metrics"]
    assert (
        first["integrity"]["final_model_hash"]
        == second["integrity"]["final_model_hash"]
    )
