"""Contratos de datos de descubrimiento y trayectoria para 4.75/4.8."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any


def add_successors(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agrega siguiente estado/acciones sin cruzar límites de vida ni tarea."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["life_key"])].append(dict(row))
    result: list[dict[str, Any]] = []
    for life_key in sorted(grouped):
        ordered = sorted(grouped[life_key], key=lambda row: int(row["decision_step"]))
        for index, row in enumerate(ordered):
            successor = ordered[index + 1] if index + 1 < len(ordered) else None
            same_task = successor is not None and successor.get("task") == row.get("task")
            enriched = dict(row)
            enriched["next_context"] = (
                list(successor["context"]) if successor is not None and same_task else None
            )
            enriched["next_valid_actions"] = (
                list(successor["valid_actions"]) if successor is not None and same_task else []
            )
            enriched["done"] = not same_task
            result.append(enriched)
    return result


def coverage(rows: Sequence[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    counts = Counter(str(row["action"]) for row in rows)
    domains: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        domains[str(row["action"])].add(str(row["family"]))
    prunes = [row for row in rows if str(row["action"]) == "PRUNE"]
    safe = sum(
        bool(
            row.get(
                "safe_prune",
                bool(row.get("committed", False))
                and not bool(row.get("invalid", False))
                and float(row.get("damage", 0.0)) <= 0.01,
            )
        )
        for row in prunes
    )
    unsafe = len(prunes) - safe
    minimum_by_action = {
        str(action): counts[str(action)] >= int(minimum)
        for action, minimum in config["minimum_by_action"].items()
    }
    minimum_domains = {
        action: len(domains[action]) >= int(config["minimum_domains_per_non_noop_action"])
        for action in ("WIDEN", "ADD_BLOCK", "PRUNE")
    }
    checks = {
        "minimum_total": len(rows) >= int(config["minimum_transitions"]),
        "minimum_by_action": all(minimum_by_action.values()),
        "minimum_domains": all(minimum_domains.values()),
        "minimum_safe_prunes": safe >= int(config["minimum_safe_prunes"]),
        "minimum_unsafe_prunes": unsafe >= int(config["minimum_unsafe_prunes"]),
        "finite": all(_finite(row) for row in rows),
        "propensities": all(0.0 < float(row["propensity"]) <= 1.0 for row in rows),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": dict(sorted(counts.items())),
        "action_checks": minimum_by_action,
        "domain_checks": minimum_domains,
        "domains": {key: sorted(value) for key, value in sorted(domains.items())},
        "safe_prunes": safe,
        "unsafe_prunes": unsafe,
        "total": len(rows),
    }


def _finite(row: dict[str, Any]) -> bool:
    values = [
        float(row["reward"]),
        float(row["propensity"]),
        *[float(value) for value in row["context"]],
    ]
    return all(math.isfinite(value) for value in values)
