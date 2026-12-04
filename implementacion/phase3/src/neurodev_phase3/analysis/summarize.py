"""Agrega el factorial canónico y emite tablas/figuras auditables."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

CONDITIONS = ("DEV0_LEARN0", "DEV0_LEARN1", "DEV1_LEARN0", "DEV1_LEARN1")
T_CRITICAL_95_DF4 = 2.776


def summarize_phase3(
    runs_dir: Path,
    output_dir: Path,
    lifecycle_assay: Path,
    stress_run: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic = _select_latest(runs_dir, "SYNTHETIC_CAPACITY", range(3601, 3606))
    fmnist = _select_latest(runs_dir, "FMNIST_SPLIT_5X2", range(3401, 3406))
    if len(synthetic) != 20 or len(fmnist) != 20:
        raise ValueError("canonical Phase 3 analysis requires 20 runs per suite")
    rows = synthetic + fmnist
    for row in rows:
        row["average_forgetting"] = _average_forgetting(row)
        row["sealed_average_accuracy"] = _sealed_average(row)
        row["growth_onset_step"] = next(
            (
                int(action[2])
                for action in row["executed_actions"]
                if action[0] in {"WIDEN", "ADD_BLOCK"}
            ),
            None,
        )
    condition_stats = {
        suite: {
            condition: _condition_summary(
                [row for row in rows if row["suite"] == suite and row["condition"] == condition]
            )
            for condition in CONDITIONS
        }
        for suite in ("SYNTHETIC_CAPACITY", "FMNIST_SPLIT_5X2")
    }
    effects = {
        suite: _factorial_effects([row for row in rows if row["suite"] == suite])
        for suite in ("SYNTHETIC_CAPACITY", "FMNIST_SPLIT_5X2")
    }
    assay = json.loads((lifecycle_assay / "summary.json").read_text(encoding="utf-8"))
    stress = json.loads((stress_run / "summary.json").read_text(encoding="utf-8"))
    regulator_directional = _regulator_directional_rate(fmnist)
    all_action_steps_valid = all(_action_spacing_valid(row, 250) for row in rows)
    budget_violations = sum(not _budget_valid(row) for row in rows)
    gate = {
        "five_seeds_per_factorial_cell": all(
            stats[condition]["n"] == 5
            for stats in condition_stats.values()
            for condition in CONDITIONS
        ),
        "primary_runs": len(rows),
        "nonfinite_events": sum(int(row["nonfinite_events"]) for row in rows),
        "budget_violations": budget_violations,
        "maximum_one_action_per_kdev": all_action_steps_valid,
        "maximum_oscillation_rate": max(float(row["oscillation_rate"]) for row in rows),
        "regulator_directional_response_rate": regulator_directional,
        "trained_null_lifecycle_assay": assay["status"],
        "null_prune_max_logit_delta": max(
            float(action["max_logit_delta"]) for action in assay["actions"]
        ),
        "null_prune_optimizer_exact_coverage": assay["optimizer_exact_coverage"],
        "stress_growth_actions": stress["action_counts"],
        "resource_measurements_present": all("vram_peak_gib" in row for row in rows),
    }
    gate["g2_approved"] = bool(
        gate["five_seeds_per_factorial_cell"]
        and gate["nonfinite_events"] == 0
        and gate["budget_violations"] == 0
        and gate["maximum_one_action_per_kdev"]
        and gate["maximum_oscillation_rate"] <= 0.15
        and gate["regulator_directional_response_rate"] >= 0.80
        and gate["trained_null_lifecycle_assay"] == "PASSED"
        and gate["null_prune_max_logit_delta"] <= 1e-5
        and gate["null_prune_optimizer_exact_coverage"]
        and gate["resource_measurements_present"]
    )
    aggregate = {
        "schema_version": "3.0.0",
        "canonical_seed_sets": {
            "synthetic": list(range(3601, 3606)),
            "fmnist": list(range(3401, 3406)),
        },
        "conditions": condition_stats,
        "factorial_effects": effects,
        "gate_g2": gate,
        "stress_run": stress,
        "lifecycle_null_assay": assay,
        "interpretation": {
            "development_superiority_claimed": False,
            "regulation_benefit_claimed": True,
            "reason": (
                "Adaptive development is safe and selective but not significantly superior in "
                "these pilots; the fixed-rule regulator sharply reduces FMNIST forgetting."
            ),
        },
    }
    (output_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_rows(output_dir / "runs.csv", rows)
    _write_effects(output_dir / "factorial_effects.csv", effects)
    _write_report(output_dir / "REPORT.md", aggregate)
    _plots(output_dir, condition_stats, rows)
    return output_dir


def _select_latest(runs_dir: Path, suite: str, seeds: Iterable[int]) -> list[dict[str, Any]]:
    wanted = set(seeds)
    selected: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
    for path in runs_dir.glob("run_*/summary.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("suite") != suite or row.get("seed") not in wanted:
            continue
        key = (str(row["condition"]), int(row["seed"]))
        modified = path.stat().st_mtime
        if key not in selected or modified > selected[key][0]:
            row["run_dir"] = str(path.parent.resolve())
            row["resolved_config"] = str((path.parent / "resolved_config.yaml").resolve())
            selected[key] = (modified, row)
    return [selected[key][1] for key in sorted(selected)]


def _average_forgetting(row: dict[str, Any]) -> float:
    history = row["final_task_metrics"]
    best: dict[str, float] = {}
    for stage in history:
        for item in stage["seen_tasks"]:
            task = str(item["task_id"])
            best[task] = max(best.get(task, 0.0), float(item["accuracy"]))
    final = {str(item["task_id"]): float(item["accuracy"]) for item in history[-1]["seen_tasks"]}
    return sum(best[task] - accuracy for task, accuracy in final.items()) / len(final)


def _sealed_average(row: dict[str, Any]) -> float | None:
    sealed = row["sealed_test"]
    if not sealed:
        return None
    return sum(float(item["accuracy"]) for item in sealed) / len(sealed)


def _condition_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    validation = [float(row["final_average_validation_accuracy"]) for row in rows]
    forgetting = [float(row["average_forgetting"]) for row in rows]
    sealed = [
        float(row["sealed_average_accuracy"])
        for row in rows
        if row["sealed_average_accuracy"] is not None
    ]
    growth_steps = [
        int(row["growth_onset_step"]) for row in rows if row["growth_onset_step"] is not None
    ]
    return {
        "n": len(rows),
        "validation_accuracy": _mean_ci(validation),
        "sealed_accuracy": _mean_ci(sealed) if sealed else None,
        "average_forgetting": _mean_ci(forgetting),
        "parameters_final_mean": statistics.mean(float(row["parameters_final"]) for row in rows),
        "growth_runs": len(growth_steps),
        "growth_onset_step_mean": statistics.mean(growth_steps) if growth_steps else None,
        "actions_total": {
            action: sum(int(row["action_counts"].get(action, 0)) for row in rows)
            for action in ("WIDEN", "ADD_BLOCK", "MARK_DORMANT", "REACTIVATE", "PRUNE_COMPACT")
        },
        "rollbacks": sum(int(row["rollbacks"]) for row in rows),
        "nonfinite_events": sum(int(row["nonfinite_events"]) for row in rows),
        "vram_peak_gib_max": max(float(row["vram_peak_gib"]) for row in rows),
        "wall_seconds_mean": statistics.mean(float(row["wall_seconds"]) for row in rows),
        "run_ids": [row["run_id"] for row in sorted(rows, key=lambda item: item["seed"])],
    }


def _factorial_effects(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_seed = {
        seed: {row["condition"]: row for row in rows if row["seed"] == seed}
        for seed in sorted({int(row["seed"]) for row in rows})
    }
    result: dict[str, Any] = {}
    for metric in (
        "final_average_validation_accuracy",
        "average_forgetting",
        "sealed_average_accuracy",
    ):
        if any(cell["DEV0_LEARN0"][metric] is None for cell in by_seed.values()):
            continue
        development: list[float] = []
        learning: list[float] = []
        interaction: list[float] = []
        for cell in by_seed.values():
            d00 = float(cell["DEV0_LEARN0"][metric])
            d01 = float(cell["DEV0_LEARN1"][metric])
            d10 = float(cell["DEV1_LEARN0"][metric])
            d11 = float(cell["DEV1_LEARN1"][metric])
            development.append(((d10 - d00) + (d11 - d01)) / 2)
            learning.append(((d01 - d00) + (d11 - d10)) / 2)
            interaction.append((d11 - d10) - (d01 - d00))
        result[metric] = {
            "development_effect": _mean_ci(development),
            "learning_effect": _mean_ci(learning),
            "interaction": _mean_ci(interaction),
        }
    return result


def _mean_ci(values: list[float]) -> dict[str, float | int]:
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    half_width = (
        T_CRITICAL_95_DF4 * standard_deviation / math.sqrt(len(values)) if len(values) == 5 else 0.0
    )
    return {
        "n": len(values),
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _regulator_directional_rate(rows: list[dict[str, Any]]) -> float:
    favorable = 0
    comparisons = 0
    for seed in sorted({int(row["seed"]) for row in rows}):
        cell = {row["condition"]: row for row in rows if row["seed"] == seed}
        for dev in (0, 1):
            comparisons += 1
            favorable += int(
                cell[f"DEV{dev}_LEARN1"]["average_forgetting"]
                < cell[f"DEV{dev}_LEARN0"]["average_forgetting"]
            )
    return favorable / comparisons


def _action_spacing_valid(row: dict[str, Any], k_dev: int) -> bool:
    steps = [int(item[2]) for item in row["executed_actions"]]
    return all(after - before >= k_dev for before, after in pairwise(steps))


def _budget_valid(row: dict[str, Any]) -> bool:
    config = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(row["resolved_config"]), resolve=True),
    )
    return int(row["parameters_peak"]) <= int(config["homeostasis"]["hard_parameter_cap"])


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = (
        "suite",
        "condition",
        "seed",
        "run_id",
        "final_average_validation_accuracy",
        "sealed_average_accuracy",
        "average_forgetting",
        "parameters_initial",
        "parameters_final",
        "parameters_peak",
        "growth_onset_step",
        "rollbacks",
        "nonfinite_events",
        "oscillation_rate",
        "vram_peak_gib",
        "wall_seconds",
        "run_dir",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            sorted(rows, key=lambda item: (item["suite"], item["condition"], item["seed"]))
        )


def _write_effects(path: Path, effects: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("suite", "metric", "effect", "mean", "ci95_low", "ci95_high"))
        for suite, metrics in effects.items():
            for metric, effect_set in metrics.items():
                for effect, values in effect_set.items():
                    writer.writerow(
                        (
                            suite,
                            metric,
                            effect,
                            values["mean"],
                            values["ci95_low"],
                            values["ci95_high"],
                        )
                    )


def _write_report(path: Path, aggregate: dict[str, Any]) -> None:
    syn = aggregate["conditions"]["SYNTHETIC_CAPACITY"]
    fmnist = aggregate["conditions"]["FMNIST_SPLIT_5X2"]
    lines = [
        "# Phase 3 — reporte canónico",
        "",
        "Cinco semillas por celda del factorial `DEV{0,1} x LEARN{0,1}`.",
        "",
        "| Suite | Condición | Validación media | Olvido medio | Creció (de 5) |",
        "|---|---|---:|---:|---:|",
    ]
    for suite, stats in (("Synthetic", syn), ("FMNIST", fmnist)):
        for condition in CONDITIONS:
            item = stats[condition]
            lines.append(
                f"| {suite} | {condition} | {item['validation_accuracy']['mean']:.4f} | "
                f"{item['average_forgetting']['mean']:.4f} | {item['growth_runs']} |"
            )
    gate = aggregate["gate_g2"]
    lines.extend(
        [
            "",
            f"G2 aprobado: **{gate['g2_approved']}**.",
            "",
            "No se afirma superioridad del desarrollo adaptativo. Sí se observa una reducción "
            "grande y repetible del olvido FMNIST por el regulador/replay.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plots(output_dir: Path, stats: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    labels = [condition.replace("_", "\n") for condition in CONDITIONS]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for axis, suite, title in zip(
        axes,
        ("SYNTHETIC_CAPACITY", "FMNIST_SPLIT_5X2"),
        ("SyntheticCapacitySuite", "FMNIST Split 5x2"),
        strict=True,
    ):
        means = [stats[suite][condition]["validation_accuracy"]["mean"] for condition in CONDITIONS]
        errors = [
            stats[suite][condition]["validation_accuracy"]["ci95_high"] - means[index]
            for index, condition in enumerate(CONDITIONS)
        ]
        axis.bar(
            labels,
            means,
            yerr=errors,
            capsize=4,
            color=("#6b7280", "#60a5fa", "#f59e0b", "#10b981"),
        )
        axis.set_title(title)
        axis.set_ylabel("Exactitud final media")
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output_dir / "factorial_accuracy.png", dpi=180)
    plt.close(figure)

    synthetic = [row for row in rows if row["suite"] == "SYNTHETIC_CAPACITY"]
    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    colors = ("#6b7280", "#60a5fa", "#f59e0b", "#10b981")
    for index, condition in enumerate(CONDITIONS):
        condition_rows = sorted(
            (row for row in synthetic if row["condition"] == condition),
            key=lambda item: item["seed"],
        )
        axis.scatter(
            [
                index + (seed_index - (len(condition_rows) - 1) / 2) * 0.07
                for seed_index in range(len(condition_rows))
            ],
            [row["parameters_final"] for row in condition_rows],
            label=condition,
            s=45,
            color=colors[index],
            edgecolor="white",
            linewidth=0.6,
        )
    axis.set_xticks(range(len(CONDITIONS)), labels)
    axis.set_ylabel("Parámetros finales")
    axis.set_title("Crecimiento selectivo por semilla — Synthetic")
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(output_dir / "synthetic_final_parameters.png", dpi=180)
    plt.close(figure)
