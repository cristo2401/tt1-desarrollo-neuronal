from __future__ import annotations

import json

from neurodev_phase2.models.dynamic_mlp import DynamicMLP

from neurodev_phase46.controller import StructuralAction
from neurodev_phase46.runner import (
    ActionOutcome,
    MetricState,
    PendingDecision,
    _delayed_reward,
    _outcome_dict,
    _valid_actions,
)


def _structure() -> dict[str, float | int]:
    return {
        "maximum_actions_per_life": 8,
        "structural_cooldown": 30,
        "hard_parameter_cap": 1_500_000,
        "widen_units": 64,
        "widen_before_add_block": 2,
        "minimum_prune_age": 120,
    }


def test_action_mask_requires_widening_before_first_block() -> None:
    model = DynamicMLP(784, 128, 10)
    initial = _valid_actions(model, [], 30, -10_000, 0, 0, _structure())
    after_two_widens = _valid_actions(model, [], 90, 30, 2, 2, _structure())
    assert initial == (StructuralAction.NOOP, StructuralAction.WIDEN)
    assert StructuralAction.ADD_BLOCK in after_two_widens


def test_noop_does_not_consume_structural_action_budget() -> None:
    model = DynamicMLP(20, 16, 4)
    actions = _valid_actions(model, [], 300, -10_000, 8, 2, _structure())
    assert actions == (StructuralAction.NOOP,)
    still_available = _valid_actions(model, [], 300, -10_000, 0, 0, _structure())
    assert StructuralAction.WIDEN in still_available


def test_reward_is_auditable_and_chance_adjusted() -> None:
    outcome = ActionOutcome(StructuralAction.WIDEN, True, False, 150_000, 0.0, 0.0, "OK")
    pending = PendingDecision(
        (0.0,) * 11,
        StructuralAction.WIDEN,
        MetricState(0.20, 0.10, 0.40, 0.80, 100_000),
        outcome,
        0.5,
    )
    after = MetricState(0.30, 0.20, 0.45, 0.82, 250_000)
    reward = _delayed_reward(
        pending,
        after,
        1_500_000,
        {
            "opportunity_weight": 1.0,
            "retention_weight": 0.35,
            "adaptation_weight": 0.20,
            "cost_weight": 0.10,
            "damage_weight": 2.0,
            "retention_damage_margin": 0.01,
            "invalid_penalty": 1.0,
        },
    )
    assert reward.opportunity_delta == 0.1
    assert reward.cost_penalty == 0.1
    assert reward.total > 0.0


def test_outcome_payload_is_json_primitive() -> None:
    payload = _outcome_dict(
        ActionOutcome(StructuralAction.NOOP, True, False, 0, 0.0, 0.0, "NOOP")
    )
    assert payload["action"] == "NOOP"
    json.dumps(payload)

