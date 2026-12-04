#!/usr/bin/env python3
"""Render the retrospective V12 resource-control comparison without recomputing it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

CONDITIONS = (
    ("SOL_FULL_T2", "SOL V12", "#2155A6"),
    ("STATIC_PARAM_MATCHED", "Estática\n≈ parámetros", "#D97706"),
    ("STATIC_COMPUTE_MATCHED", "Estática\n≈ MAC", "#15803D"),
)
SPLITS = (
    ("train_discovery", "Discovery"),
    ("held_out_composition", "Composición"),
    ("held_out_depth", "Profundidad"),
)


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema") != "phase5-sol-v12-resource-controls-analysis-v1":
        raise ValueError("expected a Phase 5-SOL V12 resource-control analysis")
    if payload.get("descriptive_only") is not True:
        raise ValueError("the input must remain explicitly descriptive-only")
    return payload


def render(input_path: Path, output_path: Path) -> None:
    payload = _load(input_path)
    summaries = payload["conditions"]
    figure, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), sharey=False)

    for row, (metric, metric_label) in enumerate(
        (("endpoint", "Accuracy final"), ("auc", "AUC de aprendizaje"))
    ):
        for column, (split, split_label) in enumerate(SPLITS):
            axis = axes[row, column]
            means = [summaries[key][metric][split]["mean"] for key, _, _ in CONDITIONS]
            sds = [summaries[key][metric][split]["sd"] for key, _, _ in CONDITIONS]
            colors = [color for _, _, color in CONDITIONS]
            positions = np.arange(len(CONDITIONS), dtype=float)
            axis.bar(
                positions,
                means,
                yerr=sds,
                capsize=4,
                color=colors,
                alpha=0.82,
                edgecolor="#172033",
                linewidth=0.7,
            )
            axis.axhline(0.5, color="#6B7280", linewidth=0.9, linestyle="--", alpha=0.7)
            axis.set_xticks(positions, [label for _, label, _ in CONDITIONS], fontsize=8.5)
            axis.set_title(split_label, fontsize=11, fontweight="bold")
            axis.grid(axis="y", alpha=0.18)
            axis.set_axisbelow(True)
            if column == 0:
                axis.set_ylabel(metric_label)
            for x_position, value in zip(positions, means, strict=True):
                axis.text(
                    x_position,
                    value + max(sds) * 1.17 + 0.004,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#111827",
                )
            lower = max(0.45, min(means) - max(sds) * 1.7 - 0.025)
            upper = min(1.0, max(means) + max(sds) * 2.25 + 0.025)
            axis.set_ylim(lower, upper)

    figure.suptitle(
        "Phase 5-SOL V12: controles estáticos pareados (6 semillas)",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.018,
        "Discovery retrospectivo contaminado. Barras: media; error: desviación estándar. "
        "No es evidencia confirmatoria ni una prueba de significancia.",
        ha="center",
        fontsize=9,
        color="#374151",
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.89,
        bottom=0.155,
        hspace=0.62,
        wspace=0.28,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=190, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.input, args.output)


if __name__ == "__main__":
    main()
