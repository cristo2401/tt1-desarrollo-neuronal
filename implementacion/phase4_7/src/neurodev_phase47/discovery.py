"""Construcción del reward multi-horizonte, cobertura y diagnóstico agrupado."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any

from neurodev_phase46.controller import StructuralAction

from neurodev_phase47.controller import ActionForestModel, augment_context


def build_transitions(
    *,
    life_key: str,
    family: str,
    detail: dict[str, Any],
    roles: list[str],
    input_features: int,
    classes: int,
    tasks: int,
    hard_cap: int,
    reward_config: dict[str, Any],
) -> list[dict[str, Any]]:
    events = detail["action_events"]
    rewards = detail["reward_events"]
    if len(events) != len(rewards) or len(events) != len(roles):
        raise RuntimeError("action, reward and exploration-role traces must align")
    rows: list[dict[str, Any]] = []
    base_names = (
        "plateau",
        "forgetting",
        "interference",
        "novelty",
        "age_fraction",
        "parameter_pressure",
        "compute_pressure",
        "redundancy",
        "recent_growth",
        "acquisition_slope",
        "retention_slope",
    )
    for index, event in enumerate(events):
        if roles[index] != "RANDOM_DECISION":
            continue
        next_index = index + 1
        if (
            next_index >= len(events)
            or roles[next_index] != "RECOVERY_NOOP"
            or events[next_index]["task"] != event["task"]
        ):
            continue
        short = _progress(rewards[index], reward_config)
        recovery = _progress(rewards[next_index], reward_config)
        long = short + recovery
        base = tuple(float(event["context"][name]) for name in base_names)
        context = augment_context(
            base,
            input_features=input_features,
            classes=classes,
            tasks=tasks,
        )
        parameter_delta = int(event["outcome"]["parameter_delta"])
        remaining = max(0.0, 1.0 - float(event["context"]["age_fraction"]))
        burden = parameter_delta / hard_cap * remaining
        reward = (
            float(reward_config["short_horizon_weight"]) * short
            + float(reward_config["long_horizon_weight"]) * long
            - float(reward_config["structural_burden_weight"]) * burden
        )
        rows.append(
            {
                "schema_version": "4.7.0",
                "transition_key": f"{life_key}:{index:03d}",
                "life_key": life_key,
                "family": family,
                "task": event["task"],
                "decision_step": event["step"],
                "action": str(event["action"]),
                "valid_actions": event["valid_actions"],
                "context": list(context),
                "propensity": float(event["propensity"]),
                "reward": reward,
                "short_progress": short,
                "long_progress": long,
                "structural_burden": burden,
                "committed": bool(event["outcome"]["committed"]),
                "invalid": bool(event["outcome"]["invalid"]),
                "damage": float(event["outcome"]["damage"]),
                "parameter_delta": parameter_delta,
            }
        )
    return rows


def coverage(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    counts = {action.value: 0 for action in StructuralAction}
    domains: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        action = str(row["action"])
        counts[action] += 1
        domains[action].add(str(row["family"]))
    action_checks = {
        action.value: counts[action.value] >= int(config["minimum_by_action"][action.value])
        for action in StructuralAction
    }
    domain_checks = {
        action.value: len(domains[action.value])
        >= int(config["minimum_domains_per_non_noop_action"])
        for action in StructuralAction
        if action is not StructuralAction.NOOP
    }
    checks = {
        "minimum_total": len(rows) >= int(config["minimum_transitions"]),
        "minimum_by_action": all(action_checks.values()),
        "minimum_domains": all(domain_checks.values()),
        "finite": all(math.isfinite(float(row["reward"])) for row in rows),
        "propensities": all(0.0 < float(row["propensity"]) <= 1.0 for row in rows),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "total": len(rows),
        "counts": counts,
        "domains": {key: sorted(value) for key, value in domains.items()},
        "action_checks": action_checks,
        "domain_checks": domain_checks,
    }


def grouped_diagnostics(
    rows: list[dict[str, Any]], controller_config: dict[str, Any], folds: int
) -> dict[str, Any]:
    life_keys = sorted({str(row["life_key"]) for row in rows})
    assignment = {
        key: int(hashlib.sha256(key.encode()).hexdigest(), 16) % folds for key in life_keys
    }
    predictions: list[dict[str, Any]] = []
    for fold in range(folds):
        train = [row for row in rows if assignment[str(row["life_key"])] != fold]
        test = [row for row in rows if assignment[str(row["life_key"])] == fold]
        if not train or not test or not _has_all_actions(train):
            continue
        model = ActionForestModel.fit(train, controller_config)
        for row in test:
            action = StructuralAction(str(row["action"]))
            mean, uncertainty = model.predict_distribution(
                tuple(float(value) for value in row["context"]), action
            )
            observed = float(row["reward"])
            predictions.append(
                {
                    "fold": fold,
                    "action": action.value,
                    "observed": observed,
                    "predicted": mean,
                    "uncertainty": uncertainty,
                    "error": mean - observed,
                }
            )
    return {
        "folds": folds,
        "grouping": "life_key",
        "overall": _summary(predictions),
        "by_action": {
            action.value: _summary(
                [row for row in predictions if row["action"] == action.value]
            )
            for action in StructuralAction
        },
        "predictions": predictions,
    }


def _progress(event: dict[str, Any], config: dict[str, Any]) -> float:
    terms = event["reward_terms"]
    retention = float(terms["retention_delta"])
    damage = float(event["outcome"]["damage"]) + float(event["outcome"]["invalid"])
    return float(
        float(config["opportunity_weight"]) * float(terms["opportunity_delta"])
        + float(config["retention_weight"]) * retention
        + float(config["adaptation_weight"]) * float(terms["adaptation_delta"])
        - float(config["retention_downside_weight"]) * max(0.0, -retention)
        - float(config["damage_weight"]) * damage
    )


def _has_all_actions(rows: list[dict[str, Any]]) -> bool:
    return {str(row["action"]) for row in rows} == {action.value for action in StructuralAction}


def _summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    if not rows:
        return {"n": 0, "mae": math.nan, "rmse": math.nan, "mean_error": math.nan}
    errors = [float(row["error"]) for row in rows]
    return {
        "n": len(rows),
        "mae": sum(abs(value) for value in errors) / len(errors),
        "rmse": math.sqrt(sum(value * value for value in errors) / len(errors)),
        "mean_error": sum(errors) / len(errors),
    }
