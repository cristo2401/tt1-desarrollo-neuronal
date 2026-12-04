"""Cobertura, ajuste y diagnósticos del descubrimiento aleatorio."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any

from neurodev_phase46.controller import (
    ActionRidgeModel,
    RewardRecord,
    StructuralAction,
    TransitionRecord,
)


def transition_from_row(row: dict[str, Any]) -> TransitionRecord:
    raw_terms = row.get("reward_terms")
    terms = None
    if isinstance(raw_terms, dict):
        terms = RewardRecord(
            opportunity_delta=float(raw_terms["opportunity_delta"]),
            retention_delta=float(raw_terms["retention_delta"]),
            adaptation_delta=float(raw_terms["adaptation_delta"]),
            cost_penalty=float(raw_terms["cost_penalty"]),
            damage_penalty=float(raw_terms["damage_penalty"]),
            retention_weight=float(raw_terms["retention_weight"]),
            adaptation_weight=float(raw_terms["adaptation_weight"]),
            cost_weight=float(raw_terms["cost_weight"]),
            damage_weight=float(raw_terms["damage_weight"]),
        )
    return TransitionRecord(
        context=tuple(float(item) for item in row["context"]),
        action=StructuralAction(str(row["action"])),
        reward=float(row["reward"]),
        reward_terms=terms,
        propensity=float(row["propensity"]),
    )


def coverage(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    counts = {action.value: 0 for action in StructuralAction}
    domains: dict[str, set[str]] = defaultdict(set)
    invalid = 0
    for row in rows:
        action = str(row["action"])
        counts[action] += 1
        domains[action].add(str(row["family"]))
        invalid += int(bool(row.get("invalid", False)))
    minimum = config["minimum_valid_by_action"]
    action_checks = {
        action.value: counts[action.value] >= int(minimum[action.value])
        for action in StructuralAction
    }
    domain_checks = {
        action.value: len(domains[action.value])
        >= int(config["minimum_domains_per_non_noop_action"])
        for action in StructuralAction
        if action is not StructuralAction.NOOP
    }
    checks = {
        "minimum_total": len(rows) >= int(config["minimum_valid_transitions"]),
        "minimum_by_action": all(action_checks.values()),
        "minimum_domains": all(domain_checks.values()),
        "all_propensities_valid": all(
            0.0 < float(row["propensity"]) <= 1.0 for row in rows
        ),
        "all_rewards_finite": all(math.isfinite(float(row["reward"])) for row in rows),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "total": len(rows),
        "counts": counts,
        "domains": {key: sorted(value) for key, value in domains.items()},
        "action_checks": action_checks,
        "domain_checks": domain_checks,
        "invalid_proposals": invalid,
    }


def fit_controller(
    rows: list[dict[str, Any]], controller_config: dict[str, Any]
) -> ActionRidgeModel:
    transitions = [transition_from_row(row) for row in rows]
    return ActionRidgeModel.fit(
        transitions,
        ridge_alpha=float(controller_config["ridge_alpha"]),
        inverse_propensity_weighting=bool(
            controller_config["inverse_propensity_weighting"]
        ),
        maximum_importance_weight=float(controller_config["maximum_importance_weight"]),
    )


def grouped_diagnostics(
    rows: list[dict[str, Any]],
    controller_config: dict[str, Any],
    folds: int,
) -> dict[str, Any]:
    """CV por vida usada sólo como diagnóstico, nunca para elegir hiperparámetros."""

    if folds < 2:
        raise ValueError("grouped diagnostics require at least two folds")
    predictions: list[dict[str, Any]] = []
    life_keys = sorted({str(row["life_key"]) for row in rows})
    fold_for_life = {
        key: int(hashlib.sha256(key.encode()).hexdigest(), 16) % folds for key in life_keys
    }
    for fold in range(folds):
        train_rows = [row for row in rows if fold_for_life[str(row["life_key"])] != fold]
        test_rows = [row for row in rows if fold_for_life[str(row["life_key"])] == fold]
        if not train_rows or not test_rows:
            continue
        model = fit_controller(train_rows, controller_config)
        for row in test_rows:
            transition = transition_from_row(row)
            prediction = model.predict(transition.context, transition.action)
            predictions.append(
                {
                    "fold": fold,
                    "life_key": row["life_key"],
                    "family": row["family"],
                    "action": transition.action.value,
                    "observed": transition.reward,
                    "predicted": prediction,
                    "error": prediction - transition.reward,
                }
            )
    by_action: dict[str, Any] = {}
    for action in StructuralAction:
        selected = [row for row in predictions if row["action"] == action.value]
        by_action[action.value] = _prediction_summary(selected)
    return {
        "folds": folds,
        "grouping": "life_key",
        "n": len(predictions),
        "overall": _prediction_summary(predictions),
        "by_action": by_action,
        "predictions": predictions,
    }


def _prediction_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    if not rows:
        return {"n": 0, "mae": math.nan, "rmse": math.nan, "mean_error": math.nan}
    errors = [float(row["error"]) for row in rows]
    return {
        "n": len(rows),
        "mae": sum(abs(value) for value in errors) / len(errors),
        "rmse": math.sqrt(sum(value * value for value in errors) / len(errors)),
        "mean_error": sum(errors) / len(errors),
    }

