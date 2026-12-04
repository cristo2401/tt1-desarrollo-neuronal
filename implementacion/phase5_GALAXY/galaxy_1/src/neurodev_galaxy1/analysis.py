"""Strict paired analysis for GALAXY.1 language validation."""

from __future__ import annotations

import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

from .benchmark import BenchmarkCondition
from .runner import TASKS, Galaxy1Config, canonical_sha256, sha256_file


class AnalysisError(ValueError):
    pass


def analyze_campaign(campaign_path: Path, *, output_path: Path | None = None) -> dict[str, object]:
    raw = json.loads(campaign_path.read_text(encoding="utf-8"))
    campaign = _object(raw, "campaign")
    if campaign.get("schema") != "phase5-galaxy1-campaign-v1":
        raise AnalysisError("campaign schema mismatch")
    observed_hash = campaign.get("payload_sha256")
    unsigned = dict(campaign)
    unsigned.pop("payload_sha256", None)
    if observed_hash != canonical_sha256(unsigned):
        raise AnalysisError("campaign payload hash mismatch")
    config_raw = _object(campaign.get("config"), "config")
    config_payload = dict(config_raw)
    config_payload["evaluation_seeds"] = tuple(config_payload["evaluation_seeds"])
    config = Galaxy1Config(**config_payload)
    if campaign.get("config_sha256") != config.sha256():
        raise AnalysisError("config hash mismatch")
    rows_raw = campaign.get("cells")
    if not isinstance(rows_raw, list):
        raise AnalysisError("campaign cells missing")
    rows = [_validate_cell(_object(item, "cell")) for item in rows_raw]
    expected = len(config.evaluation_seeds) * len(TASKS) * len(BenchmarkCondition)
    if len(rows) != expected:
        raise AnalysisError(f"expected {expected} cells, observed {len(rows)}")
    keys = {(row["seed"], row["task"], row["condition"]) for row in rows}
    if len(keys) != expected:
        raise AnalysisError("duplicate or missing benchmark cells")
    _validate_pairing(rows)

    condition_summaries = {
        condition.value: _condition_summary(
            [row for row in rows if row["condition"] == condition.value]
        )
        for condition in BenchmarkCondition
    }
    task_summaries = {task.name: _task_summary(rows, task.name) for task in TASKS}
    contrasts = {
        f"GALAXY_PROGRAM_MINUS_{control.value}": _paired_contrast(rows, control, config)
        for control in (
            BenchmarkCondition.NOOP,
            BenchmarkCondition.NATIVE_SOL,
            BenchmarkCondition.SHUFFLED_PROGRAM,
        )
    }
    technical = _technical_gates(_object(campaign.get("technical_audit"), "technical audit"), config)
    vs_noop = _object(contrasts["GALAXY_PROGRAM_MINUS_NOOP"], "noop contrast")
    vs_native = _object(contrasts["GALAXY_PROGRAM_MINUS_NATIVE_SOL"], "native contrast")
    noop_frozen = _object(vs_noop["frozen_accuracy"], "noop frozen")
    native_frozen = _object(vs_native["frozen_accuracy"], "native frozen")
    positive_tasks = sum(
        float(_object(summary["GALAXY_PROGRAM_MINUS_NOOP"], "task delta")["frozen_accuracy"])
        > 0.0
        for summary in task_summaries.values()
    )
    no_catastrophe = all(
        float(_object(summary["GALAXY_PROGRAM_MINUS_NOOP"], "task delta")["frozen_accuracy"])
        >= -0.05
        for summary in task_summaries.values()
    )
    functional = {
        "macro_frozen_advantage_over_noop_positive_ci": float(noop_frozen["ci95_low"]) > 0.0,
        "macro_frozen_noninferior_to_native_margin_0_03": float(native_frozen["ci95_low"])
        > -0.03,
        "positive_tasks_at_least_four": positive_tasks >= 4,
        "no_task_worse_than_noop_by_0_05": no_catastrophe,
    }
    all_gates = {**technical, **functional}
    status = "GALAXY1_GATE_PASS" if all(all_gates.values()) else "GALAXY1_GATE_INCOMPLETE"
    analysis: dict[str, object] = {
        "schema": "phase5-galaxy1-analysis-v1",
        "phase": "5-GALAXY.1",
        "status": status,
        "campaign_file_sha256": sha256_file(campaign_path),
        "campaign_payload_sha256": observed_hash,
        "config_sha256": config.sha256(),
        "observed_cells": len(rows),
        "expected_cells": expected,
        "condition_summaries": condition_summaries,
        "task_summaries": task_summaries,
        "paired_contrasts": contrasts,
        "technical_gates": technical,
        "functional_gates": functional,
        "positive_task_count": positive_tasks,
        "interpretation_contract": {
            "statistical_unit": "evaluation_seed",
            "tasks_are_repeated_measures": True,
            "reference_programs_fixed_before_campaign": True,
            "learned_generator_evaluated": False,
            "confirmatory_claims_allowed": False,
            "equal_compute_claims_allowed": False,
            "superiority_claims_allowed": False,
        },
    }
    analysis["analysis_sha256"] = canonical_sha256(analysis)
    if output_path is not None:
        write_json_atomic(output_path, analysis)
    return analysis


def _validate_cell(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("schema") != "phase5-galaxy1-benchmark-cell-v1":
        raise AnalysisError("cell schema mismatch")
    observed = row.get("cell_sha256")
    unsigned = dict(row)
    unsigned.pop("cell_sha256", None)
    if observed != canonical_sha256(unsigned):
        raise AnalysisError("cell hash mismatch")
    result = _object(row.get("result"), "result")
    for metric in ("acquisition_auc", "endpoint_accuracy", "frozen_accuracy"):
        value = result.get(metric)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise AnalysisError(f"{metric} must be numeric")
        if not math.isfinite(float(value)):
            raise AnalysisError(f"{metric} must be finite")
    return row


def _validate_pairing(rows: list[dict[str, Any]]) -> None:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(int(row["seed"]), str(row["task"]))].append(row)
    for group in groups.values():
        if len(group) != len(BenchmarkCondition):
            raise AnalysisError("incomplete paired condition block")
        hashes = [row["dataset_hashes"] for row in group]
        if any(value != hashes[0] for value in hashes[1:]):
            raise AnalysisError("dataset pairing mismatch")
        programs = {str(row["program_sha256"]) for row in group}
        shuffled = {str(row["shuffled_sha256"]) for row in group}
        if len(programs) != 1 or len(shuffled) != 1:
            raise AnalysisError("program pairing mismatch")


def _condition_summary(rows: list[dict[str, Any]]) -> dict[str, object]:
    results = [_object(row["result"], "result") for row in rows]
    return {
        "n_cells": len(rows),
        "n_seeds": len({row["seed"] for row in rows}),
        "mean_acquisition_auc": _mean(float(result["acquisition_auc"]) for result in results),
        "mean_endpoint_accuracy": _mean(float(result["endpoint_accuracy"]) for result in results),
        "mean_frozen_accuracy": _mean(float(result["frozen_accuracy"]) for result in results),
        "mean_active_parameters": _mean(float(result["active_parameters"]) for result in results),
    }


def _task_summary(rows: list[dict[str, Any]], task: str) -> dict[str, object]:
    selected = [row for row in rows if row["task"] == task]
    by_condition: dict[str, object] = {}
    for condition in BenchmarkCondition:
        condition_rows = [row for row in selected if row["condition"] == condition.value]
        by_condition[condition.value] = _condition_summary(condition_rows)
    deltas: dict[str, object] = {}
    for control in (
        BenchmarkCondition.NOOP,
        BenchmarkCondition.NATIVE_SOL,
        BenchmarkCondition.SHUFFLED_PROGRAM,
    ):
        paired = _paired_values(selected, control)
        deltas[f"GALAXY_PROGRAM_MINUS_{control.value}"] = {
            metric: _mean(value for _, value in values) for metric, values in paired.items()
        }
    return {"conditions": by_condition, **deltas}


def _paired_contrast(
    rows: list[dict[str, Any]], control: BenchmarkCondition, config: Galaxy1Config
) -> dict[str, object]:
    paired = _paired_values(rows, control)
    output: dict[str, object] = {}
    for metric_index, (metric, values) in enumerate(paired.items()):
        by_seed: dict[int, list[float]] = defaultdict(list)
        for seed, value in values:
            by_seed[seed].append(value)
        clusters = [sum(items) / len(items) for _, items in sorted(by_seed.items())]
        output[metric] = _bootstrap(
            clusters,
            replicates=config.bootstrap_replicates,
            seed=config.bootstrap_seed + list(BenchmarkCondition).index(control) * 101 + metric_index,
        )
    return output


def _paired_values(
    rows: list[dict[str, Any]], control: BenchmarkCondition
) -> dict[str, list[tuple[int, float]]]:
    indexed = {
        (int(row["seed"]), str(row["task"]), str(row["condition"])): row for row in rows
    }
    metrics = ("acquisition_auc", "endpoint_accuracy", "frozen_accuracy")
    output: dict[str, list[tuple[int, float]]] = {metric: [] for metric in metrics}
    blocks = {(int(row["seed"]), str(row["task"])) for row in rows}
    for seed, task in sorted(blocks):
        treatment = _object(
            indexed[(seed, task, BenchmarkCondition.GALAXY_PROGRAM.value)]["result"], "result"
        )
        baseline = _object(indexed[(seed, task, control.value)]["result"], "result")
        for metric in metrics:
            output[metric].append((seed, float(treatment[metric]) - float(baseline[metric])))
    return output


def _technical_gates(audit: dict[str, Any], config: Galaxy1Config) -> dict[str, bool]:
    references = _object(audit.get("references"), "references")
    populations = _object(audit.get("grammar_populations"), "populations")
    parameter_match = all(
        float(_object(item, "reference")["parameter_mismatch_fraction"]) <= 0.01
        for item in references.values()
    )
    grammar_complete = all(
        int(_object(item, "population")["generated"]) == config.grammar_samples_per_layout
        and int(_object(item, "population")["validation_failures"]) == 0
        for item in populations.values()
    )
    return {
        "all_six_reference_programs_present": len(references) == 6,
        "reference_parameter_mismatch_at_most_1_percent": parameter_match,
        "three_thousand_generated_programs_valid": grammar_complete,
        "invalid_programs_fail_closed": bool(audit.get("invalid_programs_rejected_by_construction")),
        "compiler_has_no_task_identity": not bool(audit.get("task_identity_in_program_or_compiler")),
    }


def _bootstrap(values: list[float], *, replicates: int, seed: int) -> dict[str, object]:
    generator = random.Random(seed)
    draws = []
    for _ in range(replicates):
        sample = [values[generator.randrange(len(values))] for _ in values]
        draws.append(sum(sample) / len(sample))
    draws.sort()
    return {
        "n_seeds": len(values),
        "values_by_seed": values,
        "mean": _mean(values),
        "ci95_low": draws[int(0.025 * (replicates - 1))],
        "ci95_high": draws[int(0.975 * (replicates - 1))],
        "bootstrap_replicates": replicates,
    }


def _mean(values: Any) -> float:
    materialized = list(values)
    return float(sum(materialized) / len(materialized))


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AnalysisError(f"{name} must be an object")
    return cast(dict[str, Any], value)


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
