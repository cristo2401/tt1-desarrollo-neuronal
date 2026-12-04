"""Agregación pareada y visualización de la vida heterogénea."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase365.io import read_json, write_json
from neurodev_phase365.metrics import memory_summary

SEQUENCE = ("text20", "har", "k49lt", "cifar100")


def analyze(
    registry_path: Path,
    frozen_path: Path,
    relearning_path: Path,
    output: Path,
) -> dict[str, Any]:
    registry = read_json(registry_path)
    frozen = read_json(frozen_path)
    relearning = read_json(relearning_path)
    validation_by_key = {
        str(row["key"]): row
        for row in cast(list[dict[str, Any]], frozen["runs"])
    }
    rows: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, raw in sorted(cast(dict[str, Any], registry["runs"]).items()):
        entry = cast(dict[str, Any], raw)
        summary = read_json(Path(str(entry["run_dir"])) / "summary.json")
        validation = validation_by_key[key]
        matrix = cast(list[list[float]], validation["checkpoint_validation_matrix"])
        memory = memory_summary(matrix, [1 / 20, 1 / 6, 1 / 49, 1 / 100])
        row = {
            "key": key,
            "seed": entry["seed"],
            "condition": entry["condition"],
            "parameters": summary["architecture_final"]["parameters"],
            "shared_parameters": summary["architecture_final"]["breakdown"]["shared"],
            "branches": len(summary["architecture_final"]["branches"]),
            "growths": len(summary["growth_events"]),
            "prunes": sum(1 for event in summary["prune_events"] if event["accepted"]),
            "parameter_steps": summary["parameter_steps"],
            "training_macs": summary["training_macs"],
            "peak_vram_bytes": summary["peak_vram_bytes"],
            **memory,
        }
        for index, name in enumerate(SEQUENCE):
            row[f"validation_{name}"] = matrix[-1][index]
        grouped[str(entry["condition"])].append(row)
        rows.append(row)

    aggregates: dict[str, Any] = {}
    numeric = [
        "parameters",
        "shared_parameters",
        "branches",
        "growths",
        "prunes",
        "parameter_steps",
        "training_macs",
        "peak_vram_bytes",
        "final_average",
        "average_forgetting",
        "average_backward_transfer",
        "average_relative_retention",
        "average_chance_normalized_retention",
        *(f"validation_{name}" for name in SEQUENCE),
    ]
    for condition, condition_rows in grouped.items():
        aggregates[condition] = {
            field: _describe([float(row[field]) for row in condition_rows]) for field in numeric
        }

    adaptive_differences: dict[str, list[float]] = {}
    by_pair = {(int(row["seed"]), str(row["condition"])): row for row in rows}
    for control in ("SHARED_STATIC", "SHARED_FROZEN", "ISOLATED_ORACLE"):
        adaptive_differences[control] = [
            float(by_pair[(seed, "SHARED_ADAPTIVE")]["average_relative_retention"])
            - float(by_pair[(seed, control)]["average_relative_retention"])
            for seed in (6501, 6502, 6503)
        ]

    relearn_summary = _summarize_relearning(cast(dict[str, Any], relearning["results"]))
    result = {
        "schema_version": "3.65.0",
        "task_aware": True,
        "runs": rows,
        "aggregates": aggregates,
        "paired_retention_differences_adaptive_minus_control": adaptive_differences,
        "relearning": relearn_summary,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "aggregate.json", result)
    _write_csv(output / "runs.csv", rows)
    _plot_memory(output / "memory_by_condition.png", grouped)
    _plot_relearning(output / "relearning_savings.png", relearn_summary)
    (output / "REPORT.md").write_text(_report(result), encoding="utf-8")
    return result


def _describe(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _summarize_relearning(results: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for raw in results.values():
        row = cast(dict[str, Any], raw)
        condition = str(row["condition"])
        for control, values in cast(
            dict[str, dict[str, int | None]], row["step_savings_retained_vs_controls"]
        ).items():
            value = values["0.95"]
            if value is not None:
                grouped[condition][control].append(float(value))
    return {
        condition: {control: _describe(values) for control, values in controls.items()}
        for condition, controls in grouped.items()
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_memory(path: Path, grouped: dict[str, list[dict[str, Any]]]) -> None:
    conditions = list(grouped)
    retention = [
        statistics.fmean(float(row["average_relative_retention"]) for row in grouped[item])
        for item in conditions
    ]
    forgetting = [
        statistics.fmean(float(row["average_forgetting"]) for row in grouped[item])
        for item in conditions
    ]
    x = np.arange(len(conditions))
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(x - 0.18, retention, 0.36, label="retención relativa")
    axis.bar(x + 0.18, forgetting, 0.36, label="olvido absoluto")
    axis.set_xticks(x, [item.replace("_", "\n") for item in conditions])
    axis.set_ylabel("métrica")
    axis.set_title("Phase 3.65 — memoria entre familias (validation)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_relearning(path: Path, summary: dict[str, Any]) -> None:
    conditions = list(summary)
    values = [
        float(summary[item].get("SCRATCH_SAME_ANATOMY", {}).get("mean", 0.0))
        for item in conditions
    ]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(conditions, values)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("pasos ahorrados hasta 95%")
    axis.set_title("Memoria latente vs scratch de igual anatomía")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _report(result: dict[str, Any]) -> str:
    aggregates = cast(dict[str, Any], result["aggregates"])
    lines = [
        "# Informe Phase 3.65 — vida heterogénea",
        "",
        "> Experimento exploratorio task-aware; no constituye evidencia de routing autónomo.",
        "",
        "## Resultados de validation",
        "",
        "| Condición | Retención relativa | Olvido | Promedio final | Parámetros | Ramas |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition, values in aggregates.items():
        lines.append(
            f"| {condition} | {values['average_relative_retention']['mean']:.3f} | "
            f"{values['average_forgetting']['mean']:.3f} | "
            f"{values['final_average']['mean']:.3f} | "
            f"{values['parameters']['mean']:.0f} | {values['branches']['mean']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Lectura",
            "",
            "Las diferencias son descriptivas (n=3). El JSON conserva cada semilla y matriz; "
            "una ventaja del oráculo aislado indica interferencia al compartir el tronco. "
            "Una ventaja adaptive frente a shared-static atribuye valor a la plasticidad "
            "estructural.",
            "",
        ]
    )
    return "\n".join(lines)
