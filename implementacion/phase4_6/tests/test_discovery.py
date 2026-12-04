from __future__ import annotations

from neurodev_phase46.controller import FEATURE_NAMES, StructuralAction
from neurodev_phase46.discovery import coverage, fit_controller


def _row(action: StructuralAction, family: str, offset: float) -> dict[str, object]:
    return {
        "life_key": f"{family}-{offset}",
        "family": family,
        "action": action.value,
        "context": [offset + index / 100 for index in range(len(FEATURE_NAMES))],
        "reward": offset,
        "reward_terms": None,
        "propensity": 0.25,
        "invalid": False,
    }


def test_coverage_requires_actions_and_domains() -> None:
    rows = [
        _row(action, family, float(index + 1))
        for index, (action, family) in enumerate(
            (
                (StructuralAction.NOOP, "a"),
                (StructuralAction.WIDEN, "a"),
                (StructuralAction.WIDEN, "b"),
                (StructuralAction.ADD_BLOCK, "a"),
                (StructuralAction.ADD_BLOCK, "b"),
                (StructuralAction.PRUNE, "a"),
                (StructuralAction.PRUNE, "b"),
            )
        )
    ]
    result = coverage(
        rows,
        {
            "minimum_valid_transitions": 7,
            "minimum_valid_by_action": {
                "NOOP": 1,
                "WIDEN": 2,
                "ADD_BLOCK": 2,
                "PRUNE": 2,
            },
            "minimum_domains_per_non_noop_action": 2,
        },
    )
    assert result["passed"] is True


def test_discovery_fit_uses_ipw_and_support() -> None:
    rows = [
        _row(action, "a", float(index + 1))
        for index, action in enumerate(StructuralAction)
        for _ in range(3)
    ]
    model = fit_controller(
        rows,
        {
            "ridge_alpha": 1.0,
            "inverse_propensity_weighting": True,
            "maximum_importance_weight": 10.0,
        },
    )
    assert model.inverse_propensity_weighting is True
    assert model.feature_min is not None
    assert all(model.sample_counts[action] == 3 for action in StructuralAction)

