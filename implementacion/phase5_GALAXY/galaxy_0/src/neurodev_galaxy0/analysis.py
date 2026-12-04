"""Strict descriptive analysis for a complete GALAXY.0 campaign."""

from __future__ import annotations

import json
import math
import os
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

from neurodev_phase5sol1.arena import Capability

from .contracts import Galaxy0Config, SelectionCondition, canonical_sha256
from .runner import sha256_file


class AnalysisError(ValueError):
    pass


def analyze_campaign(campaign_path: Path, *, output_path: Path | None = None) -> dict[str, object]:
    raw = json.loads(campaign_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AnalysisError("campaign must be a JSON object")
    campaign = cast(dict[str, Any], raw)
    if campaign.get("schema") != "phase5-galaxy0-campaign-v1":
        raise AnalysisError("campaign schema mismatch")
    observed_hash = campaign.get("payload_sha256")
    unsigned = dict(campaign)
    unsigned.pop("payload_sha256", None)
    if observed_hash != canonical_sha256(unsigned):
        raise AnalysisError("campaign payload SHA-256 mismatch")
    config_payload = campaign.get("config")
    if not isinstance(config_payload, dict):
        raise AnalysisError("campaign config missing")
    config_data = dict(config_payload)
    config_data["discovery_seeds"] = tuple(config_data["discovery_seeds"])
    config_data["evaluation_seeds"] = tuple(config_data["evaluation_seeds"])
    config = Galaxy0Config(**config_data)
    if campaign.get("config_sha256") != config.sha256():
        raise AnalysisError("campaign config hash mismatch")
    rows = campaign.get("evaluation")
    if not isinstance(rows, list):
        raise AnalysisError("evaluation rows missing")
    expected = len(config.evaluation_seeds) * len(Capability) * len(SelectionCondition)
    if len(rows) != expected:
        raise AnalysisError(f"expected {expected} evaluation cells, observed {len(rows)}")
    parsed = [_validate_row(cast(dict[str, Any], row)) for row in rows]
    keys = {(row["seed"], row["capability"], row["condition"]) for row in parsed}
    if len(keys) != expected:
        raise AnalysisError("evaluation cells are duplicated or missing")

    summaries = {
        condition.value: _summarize(
            [row for row in parsed if row["condition"] == condition.value]
        )
        for condition in SelectionCondition
    }
    contrasts: dict[str, object] = {}
    for control in (
        SelectionCondition.NOOP,
        SelectionCondition.RANDOM_SAFE,
        SelectionCondition.FIXED_LAYOUT,
    ):
        contrasts[f"SUPPORT_RANKER_MINUS_{control.value}"] = _paired_contrast(
            parsed,
            SelectionCondition.SUPPORT_RANKER,
            control,
            config,
        )

    ranker = summaries[SelectionCondition.SUPPORT_RANKER.value]
    random_summary = summaries[SelectionCondition.RANDOM_SAFE.value]
    ranker_vs_noop = cast(
        dict[str, object], contrasts["SUPPORT_RANKER_MINUS_NOOP"]
    )
    utility_ci = cast(dict[str, object], ranker_vs_noop["deployed_utility_advantage"])
    gates = {
        "nonzero_structural_commits": _number(ranker["acceptance_rate"]) >= 0.20,
        "ood_rate_at_most_10_percent": _number(ranker["ood_rate"]) <= 0.10,
        "fallback_rate_at_most_25_percent": _number(ranker["fallback_rate"]) <= 0.25,
        "selection_accuracy_above_random": _number(ranker["selection_accuracy"])
        > _number(random_summary["selection_accuracy"]),
        "paired_utility_lower_ci_above_zero": _number(utility_ci["ci95_low"]) > 0.0,
    }
    status = "GALAXY0_GATE_PASS" if all(gates.values()) else "GALAXY0_GATE_INCOMPLETE"
    analysis: dict[str, object] = {
        "schema": "phase5-galaxy0-analysis-v1",
        "phase": "5-GALAXY.0",
        "status": status,
        "campaign_file_sha256": sha256_file(campaign_path),
        "campaign_payload_sha256": observed_hash,
        "config_sha256": config.sha256(),
        "observed_cells": len(parsed),
        "expected_cells": expected,
        "summaries": summaries,
        "paired_contrasts": contrasts,
        "mechanism_gates": gates,
        "interpretation_contract": {
            "unit": "evaluation_seed",
            "capabilities_are_repeated_measures": True,
            "oracle_is_diagnostic_only": True,
            "legacy_arena_is_retrospective_contaminated_discovery": True,
            "confirmatory_claims_allowed": False,
            "superiority_claims_allowed": False,
            "free_program_generation_claims_allowed": False,
        },
    }
    analysis["analysis_sha256"] = canonical_sha256(analysis)
    if output_path is not None:
        _write_json_atomic(output_path, analysis)
    return analysis


def _validate_row(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("schema") != "phase5-galaxy0-evaluation-cell-v1":
        raise AnalysisError("evaluation cell schema mismatch")
    observed = row.get("cell_sha256")
    unsigned = dict(row)
    unsigned.pop("cell_sha256", None)
    if observed != canonical_sha256(unsigned):
        raise AnalysisError("evaluation cell SHA-256 mismatch")
    for key in (
        "selection_regret",
        "deployed_utility_advantage",
        "deployed_frozen_advantage",
    ):
        value = row.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise AnalysisError(f"{key} must be numeric")
        if not math.isfinite(float(value)):
            raise AnalysisError(f"{key} must be finite")
    if row.get("condition") not in {item.value for item in SelectionCondition}:
        raise AnalysisError("unknown selection condition")
    return row


def _summarize(rows: list[dict[str, Any]]) -> dict[str, object]:
    if not rows:
        raise AnalysisError("cannot summarize an empty condition")
    transactions = [cast(dict[str, Any], row["transaction"]) for row in rows]
    deployed = [cast(dict[str, Any], row["deployed"]) for row in rows]
    return {
        "n_cells": len(rows),
        "n_seeds": len({row["seed"] for row in rows}),
        "selection_accuracy": _mean(float(row["selection_correct"]) for row in rows),
        "mean_selection_regret": _mean(float(row["selection_regret"]) for row in rows),
        "acceptance_rate": _mean(float(item["accepted"]) for item in transactions),
        "rollback_rate": _mean(float(item["rolled_back"]) for item in transactions),
        "ood_rate": _mean(float(row["ood"]) for row in rows),
        "fallback_rate": _mean(float(row["fallback"]) for row in rows),
        "mean_deployed_utility": _mean(float(item["utility"]) for item in deployed),
        "mean_deployed_frozen_accuracy": _mean(
            float(item["frozen_accuracy"]) for item in deployed
        ),
        "mean_deployed_utility_advantage": _mean(
            float(row["deployed_utility_advantage"]) for row in rows
        ),
        "mean_deployed_frozen_advantage": _mean(
            float(row["deployed_frozen_advantage"]) for row in rows
        ),
        "selected_action_counts": _counts(str(row["selected_action"]) for row in rows),
        "deployed_action_counts": _counts(str(item["deployed_action"]) for item in transactions),
    }


def _paired_contrast(
    rows: list[dict[str, Any]],
    treatment: SelectionCondition,
    control: SelectionCondition,
    config: Galaxy0Config,
) -> dict[str, object]:
    indexed = {
        (int(row["seed"]), str(row["capability"]), str(row["condition"])): row
        for row in rows
    }
    metrics = (
        "deployed_utility_advantage",
        "deployed_frozen_advantage",
    )
    output: dict[str, object] = {}
    for metric in metrics:
        seed_values: dict[int, list[float]] = defaultdict(list)
        for seed in config.evaluation_seeds:
            for capability in Capability:
                treated = indexed[(seed, capability.value, treatment.value)]
                baseline = indexed[(seed, capability.value, control.value)]
                seed_values[seed].append(float(treated[metric]) - float(baseline[metric]))
        clusters = [sum(values) / len(values) for _, values in sorted(seed_values.items())]
        output[metric] = _bootstrap_summary(
            clusters,
            replicates=config.bootstrap_replicates,
            seed=config.bootstrap_seed + len(output) * 101 + list(SelectionCondition).index(control),
        )
    return output


def _bootstrap_summary(values: list[float], *, replicates: int, seed: int) -> dict[str, object]:
    if not values:
        raise AnalysisError("bootstrap requires observations")
    generator = random.Random(seed)
    samples = []
    for _ in range(replicates):
        draw = [values[generator.randrange(len(values))] for _ in values]
        samples.append(sum(draw) / len(draw))
    samples.sort()
    low = samples[int(0.025 * (replicates - 1))]
    high = samples[int(0.975 * (replicates - 1))]
    return {
        "n_seeds": len(values),
        "values_by_seed": values,
        "mean": sum(values) / len(values),
        "ci95_low": low,
        "ci95_high": high,
        "bootstrap_replicates": replicates,
    }


def _mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return sum(materialized) / len(materialized)


def _counts(values: Iterable[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result


def _number(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise AnalysisError("expected a numeric summary value")
    result = float(value)
    if not math.isfinite(result):
        raise AnalysisError("summary value must be finite")
    return result


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite analysis: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
