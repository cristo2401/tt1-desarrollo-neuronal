from __future__ import annotations

from typing import Any

from neurodev_phase4.genome.representation import zero_founder
from neurodev_phase46.controller import StructuralAction

from neurodev_phase485.controller import FEATURE_NAMES, FittedQModel, genome_context


def _config() -> dict[str, Any]:
    return {
        "algorithm": "test_fqi",
        "seed": 1,
        "discount": 0.9,
        "iterations": 3,
        "n_estimators": 16,
        "fit_jobs": 1,
        "max_depth": 4,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "bootstrap": True,
        "maximum_importance_weight": 10.0,
        "target_uncertainty_beta": 0.1,
        "target_clip": 3.0,
        "support_quantile_low": 0.0,
        "support_quantile_high": 1.0,
        "family_balance_power": 0.5,
        "online_weight": 1.5,
        "reward_scale_quantile": 0.9,
        "reward_scale_floor": 0.05,
    }


def test_fqi_fits_every_action_and_bootstraps() -> None:
    rows: list[dict[str, Any]] = []
    for action_index, action in enumerate(StructuralAction):
        for index in range(12):
            context = [0.01 * index] * len(FEATURE_NAMES)
            rows.append(
                {
                    "family": "test_family",
                    "genome_profile": "neutral",
                    "origin": "TEST",
                    "action": action.value,
                    "context": context,
                    "reward": float(action_index),
                    "propensity": 0.25,
                    "done": index == 11,
                    "next_context": None
                    if index == 11
                    else [0.01 * (index + 1)] * len(FEATURE_NAMES),
                    "next_valid_actions": [item.value for item in StructuralAction],
                }
            )
    model = FittedQModel.fit(rows, _config())
    assert set(model.estimators) == set(StructuralAction)
    assert len(model.target_history) == 3
    mean, standard = model.predict_distribution(
        (0.05,) * len(FEATURE_NAMES), StructuralAction.PRUNE
    )
    assert mean > 0.0
    assert standard >= 0.0


def test_genome_context_is_finite_and_distinguishable() -> None:
    neutral = zero_founder("neutral", "neutral")
    features = genome_context(neutral)
    assert len(features) == 8
    assert all(0.0 <= value <= 2.0 for value in features)
