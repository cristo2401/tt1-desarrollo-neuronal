"""Conversión auditable de vidas on-policy a transiciones MDP."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from neurodev_phase46.controller import FEATURE_NAMES as BASE_FEATURE_NAMES

from neurodev_phase485.controller import augment_state


def from_lifetime(
    *,
    life_key: str,
    family: str,
    detail: dict[str, Any],
    input_features: int,
    classes: int,
    tasks: int,
    genome_profile: str,
    genome_features: tuple[float, ...],
    hard_cap: int,
    reward_config: dict[str, Any],
) -> list[dict[str, Any]]:
    actions = list(detail["action_events"])
    rewards = list(detail["reward_events"])
    if len(actions) != len(rewards):
        raise ValueError(
            f"on-policy life must expose one reward per action: {len(actions)} != {len(rewards)}"
        )
    rows: list[dict[str, Any]] = []
    for index, (action_event, reward_event) in enumerate(zip(actions, rewards, strict=True)):
        if action_event["action"] != reward_event["action"]:
            raise ValueError("action/reward sequence mismatch")
        context = augment_state(
            reward_event["context"],
            input_features=input_features,
            classes=classes,
            tasks=tasks,
            genome_features=genome_features,
        )
        successor = actions[index + 1] if index + 1 < len(actions) else None
        same_task = successor is not None and successor["task"] == action_event["task"]
        next_context = (
            list(
                augment_state(
                    tuple(float(successor["context"][name]) for name in BASE_FEATURE_NAMES),
                    input_features=input_features,
                    classes=classes,
                    tasks=tasks,
                    genome_features=genome_features,
                )
            )
            if same_task and successor is not None
            else None
        )
        terms = reward_event["reward_terms"]
        retention = float(terms["retention_delta"])
        outcome = reward_event["outcome"]
        signed_burden = float(outcome["parameter_delta"]) / hard_cap * max(0.0, 1.0 - context[4])
        total = (
            float(reward_config["opportunity_weight"]) * float(terms["opportunity_delta"])
            + float(reward_config["retention_weight"]) * retention
            + float(reward_config["adaptation_weight"]) * float(terms["adaptation_delta"])
            - float(reward_config["retention_downside_weight"]) * max(0.0, -retention)
            - float(reward_config["structural_burden_weight"]) * signed_burden
            - float(reward_config["damage_weight"]) * float(outcome["damage"])
            - float(reward_config["invalid_penalty"]) * int(bool(outcome["invalid"]))
        )
        row = {
            "schema_version": "4.85.0",
            "transition_key": f"{life_key}:{index:03d}",
            "life_key": life_key,
            "family": family,
            "genome_profile": genome_profile,
            "task": action_event["task"],
            "decision_step": int(action_event["step"]),
            "action": str(action_event["action"]),
            "valid_actions": list(action_event["valid_actions"]),
            "context": list(context),
            "reward": total,
            "propensity": float(reward_event["propensity"]),
            "parameter_delta": int(outcome["parameter_delta"]),
            "damage": float(outcome["damage"]),
            "invalid": bool(outcome["invalid"]),
            "committed": bool(outcome["committed"]),
            "next_context": next_context,
            "next_valid_actions": list(successor["valid_actions"])
            if same_task and successor is not None
            else [],
            "done": not same_task,
            "origin": "P485_CURRICULUM_ON_POLICY",
        }
        if not _finite(row):
            raise ValueError("non-finite curriculum transition")
        rows.append(row)
    return rows


def curriculum_coverage(
    rows: list[dict[str, Any]], online_count: int, config: dict[str, Any]
) -> dict[str, Any]:
    counts = Counter(str(row["action"]) for row in rows)
    action_checks = {
        str(action): counts[str(action)] >= int(minimum)
        for action, minimum in config["minimum_action_counts"].items()
    }
    checks = {
        "minimum_total": len(rows) >= int(config["minimum_total_transitions"]),
        "minimum_online": online_count >= int(config["minimum_online_transitions"]),
        "minimum_actions": all(action_checks.values()),
        "finite": all(_finite(row) for row in rows),
        "propensities": all(0.0 < float(row["propensity"]) <= 1.0 for row in rows),
        "successors": all(bool(row["done"]) == (row.get("next_context") is None) for row in rows),
        "genome_profiles": len({str(row["genome_profile"]) for row in rows})
        >= int(config["minimum_genome_profiles"]),
        "families": len({str(row["family"]) for row in rows}) >= int(config["minimum_families"]),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "action_checks": action_checks,
        "counts": dict(sorted(counts.items())),
        "total": len(rows),
        "online": online_count,
        "genome_profiles": sorted({str(row["genome_profile"]) for row in rows}),
        "families": sorted({str(row["family"]) for row in rows}),
    }


def _finite(row: dict[str, Any]) -> bool:
    values = [
        float(row["reward"]),
        float(row["propensity"]),
        *[float(value) for value in row["context"]],
    ]
    if row.get("next_context") is not None:
        values.extend(float(value) for value in row["next_context"])
    return all(math.isfinite(value) for value in values)
