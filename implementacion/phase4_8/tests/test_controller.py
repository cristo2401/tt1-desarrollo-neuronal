from __future__ import annotations

from typing import Any

from neurodev_phase46.controller import StructuralAction

from neurodev_phase48.controller import FittedQModel


def _config() -> dict[str, Any]:
    return {
        "algorithm": "test_fqi",
        "seed": 1,
        "discount": 0.9,
        "iterations": 3,
        "n_estimators": 16,
        "max_depth": 4,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "bootstrap": True,
        "maximum_importance_weight": 10.0,
        "target_uncertainty_beta": 0.1,
        "target_clip": 3.0,
        "support_quantile_low": 0.0,
        "support_quantile_high": 1.0,
    }


def test_fqi_fits_every_action_and_bootstraps() -> None:
    rows: list[dict[str, Any]] = []
    for action_index, action in enumerate(StructuralAction):
        for index in range(12):
            context = [0.01 * index] * 14
            rows.append(
                {
                    "action": action.value,
                    "context": context,
                    "reward": float(action_index),
                    "propensity": 0.25,
                    "done": index == 11,
                    "next_context": None if index == 11 else [0.01 * (index + 1)] * 14,
                    "next_valid_actions": [item.value for item in StructuralAction],
                }
            )
    model = FittedQModel.fit(rows, _config())
    assert set(model.estimators) == set(StructuralAction)
    assert len(model.target_history) == 3
    mean, standard = model.predict_distribution((0.05,) * 14, StructuralAction.PRUNE)
    assert mean > 0.0
    assert standard >= 0.0
