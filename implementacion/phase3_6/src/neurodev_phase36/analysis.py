"""Agregación pareada de adquisición, retención congelada y reaprendizaje."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt

from neurodev_phase36.io import write_json


def analyze(
    registry_path: Path,
    frozen_path: Path,
    relearning_path: Path,
    output_dir: Path,
) -> Path:
    registry = cast(dict[str, Any], json.loads(registry_path.read_text(encoding="utf-8")))
    frozen = cast(dict[str, Any], json.loads(frozen_path.read_text(encoding="utf-8")))
    relearning = cast(dict[str, Any], json.loads(relearning_path.read_text(encoding="utf-8")))
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for key, raw in cast(dict[str, Any], registry["runs"]).items():
        entry = cast(dict[str, Any], raw)
        summary = cast(
            dict[str, Any],
            json.loads((Path(str(entry["run_dir"])) / "summary.json").read_text(encoding="utf-8")),
        )
        frozen_row = cast(dict[str, Any], cast(dict[str, Any], frozen["runs"])[key])
        groups.setdefault(str(entry["stream"]), {}).setdefault(str(entry["condition"]), []).append(
            {"entry": entry, "summary": summary, "frozen": frozen_row}
        )
    aggregate: dict[str, Any] = {}
    for stream, conditions in groups.items():
        aggregate[stream] = {}
        for condition, rows in conditions.items():
            aggregate[stream][condition] = {
                "validation_final_average": _stats(
                    [
                        float(row["frozen"]["memory_metrics_validation"]["final_average"])
                        for row in rows
                    ]
                ),
                "validation_forgetting": _stats(
                    [
                        float(row["frozen"]["memory_metrics_validation"]["forgetting"])
                        for row in rows
                    ]
                ),
                "validation_backward_transfer": _stats(
                    [
                        float(row["frozen"]["memory_metrics_validation"]["backward_transfer"])
                        for row in rows
                    ]
                ),
                "parameters_final": _stats(
                    [float(row["summary"]["architecture_final"]["parameters"]) for row in rows]
                ),
                "growth_count_total": sum(int(row["summary"]["growth_count"]) for row in rows),
                "prune_count_total": sum(int(row["summary"]["prune_count"]) for row in rows),
                "vram_peak_gib_max": max(float(row["summary"]["vram_peak_gib"]) for row in rows),
            }
    paired: dict[str, Any] = {}
    for stream, conditions in groups.items():
        adaptive = {
            int(row["entry"]["seed"]): row for row in conditions["ADAPTIVE_PRUNE"]
        }
        paired[stream] = {}
        for control, rows in conditions.items():
            if control == "ADAPTIVE_PRUNE":
                continue
            control_by_seed = {int(row["entry"]["seed"]): row for row in rows}
            final_deltas: list[float] = []
            forgetting_deltas: list[float] = []
            for seed, adaptive_row in adaptive.items():
                control_row = control_by_seed[seed]
                final_deltas.append(
                    float(adaptive_row["frozen"]["memory_metrics_validation"]["final_average"])
                    - float(control_row["frozen"]["memory_metrics_validation"]["final_average"])
                )
                forgetting_deltas.append(
                    float(adaptive_row["frozen"]["memory_metrics_validation"]["forgetting"])
                    - float(control_row["frozen"]["memory_metrics_validation"]["forgetting"])
                )
            paired[stream][control] = {
                "final_average_delta": _stats(final_deltas),
                "forgetting_delta": _stats(forgetting_deltas),
            }
    recovery = _aggregate_relearning(relearning)
    result = {
        "schema_version": "3.6.0",
        "status": "PHASE36_COMPLETE",
        "runs": len(cast(dict[str, Any], registry["runs"])),
        "frozen_status": frozen["status"],
        "aggregate": aggregate,
        "paired_adaptive_prune_minus_control": paired,
        "relearning": recovery,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "aggregate_final.json"
    write_json(output, result)
    _plot(aggregate, output_dir / "retention_forgetting.png")
    (output_dir / "REPORT.md").write_text(_markdown(result), encoding="utf-8")
    return output


def _aggregate_relearning(payload: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for raw in cast(dict[str, Any], payload["runs"]).values():
        run = cast(dict[str, Any], raw)
        key = f"{run['stream']}:{run['condition']}"
        bucket = grouped.setdefault(
            key,
            {
                "savings_small_90": [],
                "savings_small_95": [],
                "savings_same_90": [],
                "savings_same_95": [],
                "retained_95": [],
            },
        )
        for task in run["tasks"]:
            values = cast(dict[str, Any], task)
            savings_small = cast(
                dict[str, Any], values["relearning_savings_vs_scratch_small"]
            )
            savings_same = cast(
                dict[str, Any], values["relearning_savings_vs_scratch_same_anatomy"]
            )
            if savings_small["90%"] is not None:
                bucket["savings_small_90"].append(float(savings_small["90%"]))
            if savings_small["95%"] is not None:
                bucket["savings_small_95"].append(float(savings_small["95%"]))
            if savings_same["90%"] is not None:
                bucket["savings_same_90"].append(float(savings_same["90%"]))
            if savings_same["95%"] is not None:
                bucket["savings_same_95"].append(float(savings_same["95%"]))
            retained = values["arms"]["RETAINED"]["steps_to_target"]["95%"]
            if retained is not None:
                bucket["retained_95"].append(float(retained))
    return {
        key: {metric: _stats(values) for metric, values in metrics.items()}
        for key, metrics in grouped.items()
    }


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "standard_deviation": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean = statistics.fmean(values)
    if len(values) == 1:
        return {
            "n": 1,
            "mean": mean,
            "standard_deviation": 0.0,
            "ci95_low": mean,
            "ci95_high": mean,
        }
    deviation = statistics.stdev(values)
    critical = 2.776 if len(values) == 5 else 1.96
    margin = critical * deviation / math.sqrt(len(values))
    return {
        "n": len(values),
        "mean": mean,
        "standard_deviation": deviation,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def _plot(aggregate: dict[str, Any], path: Path) -> None:
    streams = list(aggregate)
    conditions = ["ADAPTIVE_PRUNE", "ADAPTIVE_GROW_ONLY", "STATIC_SMALL", "STATIC_LARGE"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    width = 0.18
    for index, condition in enumerate(conditions):
        positions = [item + (index - 1.5) * width for item in range(len(streams))]
        axes[0].bar(
            positions,
            [
                aggregate[stream][condition]["validation_final_average"]["mean"]
                for stream in streams
            ],
            width,
            label=condition,
        )
        axes[1].bar(
            positions,
            [aggregate[stream][condition]["validation_forgetting"]["mean"] for stream in streams],
            width,
            label=condition,
        )
    for axis, title in zip(axes, ("Retención final", "Forgetting"), strict=True):
        axis.set_xticks(range(len(streams)), streams)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.6 — resultado final",
        "",
        f"Estado: `{result['status']}`. Runs de adquisición: {result['runs']}.",
        "",
        "| Stream | Condición | Retención final | Forgetting | Parámetros |",
        "|---|---|---:|---:|---:|",
    ]
    for stream, conditions in result["aggregate"].items():
        for condition, values in conditions.items():
            lines.append(
                f"| {stream} | {condition} | "
                f"{values['validation_final_average']['mean']:.4f} | "
                f"{values['validation_forgetting']['mean']:.4f} | "
                f"{values['parameters_final']['mean']:.0f} |"
            )
    lines.extend(
        [
            "",
            "Los intervalos, deltas pareados y curvas de reaprendizaje están en "
            "`aggregate_final.json`.",
        ]
    )
    return "\n".join(lines) + "\n"
