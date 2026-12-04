from __future__ import annotations

from neurodev_phase46.controller import StructuralAction

from neurodev_phase47.controller import (
    FEATURE_NAMES,
    ActionForestModel,
    AlternatingRandomPolicy,
    ConservativeForestPolicy,
    augment_context,
)


def test_context_adds_static_complexity() -> None:
    result = augment_context((0.0,) * 11, input_features=784, classes=10, tasks=5)
    assert len(result) == len(FEATURE_NAMES) == 14
    assert all(0.0 < value <= 1.0 for value in result[-3:])


def test_alternating_random_forces_recovery_noop() -> None:
    policy = AlternatingRandomPolicy(
        7,
        {"NOOP": 0.0, "WIDEN": 1.0, "ADD_BLOCK": 0.0, "PRUNE": 0.0},
    )
    context = (0.0,) * 11
    valid = (StructuralAction.NOOP, StructuralAction.WIDEN)
    first = policy.select(context, valid)
    assert first is StructuralAction.WIDEN
    assert policy.last_propensity == 1.0
    policy.observe(context, first, 0.1)
    second = policy.select(context, valid)
    assert second is StructuralAction.NOOP
    assert policy.selection_roles == ["RANDOM_DECISION", "RECOVERY_NOOP"]


def test_forest_policy_falls_back_outside_static_support() -> None:
    rows = []
    for action_index, action in enumerate(StructuralAction):
        for index in range(20):
            context = [0.1 + index / 1000] * 11
            context.extend((0.8, 0.5, 0.7))
            rows.append(
                {
                    "action": action.value,
                    "context": context,
                    "reward": float(action_index),
                    "propensity": 0.25,
                }
            )
    config = {
        "algorithm": "per_action_extra_trees_lcb",
        "seed": 1,
        "n_estimators": 16,
        "max_depth": 4,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "bootstrap": True,
        "inverse_propensity_weighting": True,
        "maximum_importance_weight": 10.0,
    }
    model = ActionForestModel.fit(rows, config)
    policy = ConservativeForestPolicy(
        model,
        input_features=3072,
        classes=100,
        tasks=5,
        margin=0.0,
        uncertainty_beta=0.0,
        minimum_samples_per_action=1,
    )
    chosen = policy.select(
        (0.11,) * 11, (StructuralAction.NOOP, StructuralAction.ADD_BLOCK)
    )
    assert chosen is StructuralAction.NOOP
    assert policy.ood_count == 1

