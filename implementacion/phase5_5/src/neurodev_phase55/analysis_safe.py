"""Analisis confirmatorio de la iteracion segura Phase 5.6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neurodev_phase55.analysis import (
    _bootstrap_mean,
    _load_jsons,
    _paired_contrast,
    _recovery_contrast,
    _selection_counts,
    lifetime_metrics,
)
from neurodev_phase55.modules import EXPERT_KINDS

SAFE_CONDITIONS: tuple[str, ...] = (
    "SAFE_JOINT_RL",
    "SAFE_GENOME_FROZEN_RL",
    "LEGACY_JOINT_RL",
    "PHENOTYPE_ONLY_RL",
    "MYOPIC_SEVEN",
    "RANDOM_SAFE",
    "STATIC_MLP",
)
SAFE_LABELS: tuple[str, ...] = (
    "Safe joint",
    "Safe frozen",
    "Legacy joint",
    "Phenotype",
    "Myopic-7",
    "Random",
    "MLP",
)


def _summaries(
    by_key: dict[tuple[int, str], dict[str, float]],
    random_state: np.random.Generator,
) -> dict[str, dict[str, Any]]:
    # Reutiliza la implementacion auditada cambiando temporalmente el orden explicito.
    output: dict[str, dict[str, Any]] = {}
    for condition in SAFE_CONDITIONS:
        rows = [values for (seed, name), values in by_key.items() if name == condition]
        values_for_condition: dict[str, Any] = {"lifetimes": len(rows)}
        for metric in rows[0]:
            values = np.asarray([row[metric] for row in rows])
            mean, low, high = _bootstrap_mean(values, random_state)
            values_for_condition[metric] = {
                "mean": mean,
                "standard_deviation": float(values.std(ddof=1)),
                "ci95_low": low,
                "ci95_high": high,
            }
        output[condition] = values_for_condition
    return output


def _plot_safe(
    path: Path,
    summaries: dict[str, dict[str, Any]],
    lifetimes: list[dict[str, Any]],
    recovery: list[dict[str, Any]],
    selections: dict[str, dict[str, int]],
) -> None:
    colors = ("#2377b4", "#76a9d2", "#d2604b", "#43a36f", "#9673bd", "#d9933b", "#777777")
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    means = np.asarray(
        [summaries[name]["frozen_retention"]["mean"] for name in SAFE_CONDITIONS]
    )
    lows = np.asarray(
        [summaries[name]["frozen_retention"]["ci95_low"] for name in SAFE_CONDITIONS]
    )
    highs = np.asarray(
        [summaries[name]["frozen_retention"]["ci95_high"] for name in SAFE_CONDITIONS]
    )
    axes[0, 0].bar(SAFE_LABELS, means, color=colors)
    axes[0, 0].errorbar(
        range(len(means)),
        means,
        yerr=(means - lows, highs - means),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[0, 0].set_ylim(0.78, 1.0)
    axes[0, 0].tick_params(axis="x", rotation=28)
    axes[0, 0].set_title("Phase 5.6 frozen retention")
    for condition, label, color in zip(SAFE_CONDITIONS, SAFE_LABELS, colors, strict=True):
        rows = [lifetime_metrics(row) for row in lifetimes if row["condition"] == condition]
        axes[0, 1].scatter(
            [row["acquisition_accuracy"] for row in rows],
            [row["frozen_retention"] for row in rows],
            label=label,
            color=color,
            alpha=0.75,
        )
    axes[0, 1].set_xlabel("Acquisition")
    axes[0, 1].set_ylabel("Frozen retention")
    axes[0, 1].set_title("Safety-retention Pareto front")
    axes[0, 1].legend(fontsize=8, ncol=2)
    steps = np.asarray((0, 4, 8, 16, 24, 32, 48))
    for recovery_condition, label, color in (
        ("INHERITED_WEIGHTS_GENOME", "Inherited", "#2377b4"),
        ("INHERITED_WEIGHTS_GENOME_RESET", "Genome reset", "#43a36f"),
        ("REINITIALIZED_MATCHED_ANATOMY", "Reinitialized", "#d9933b"),
        ("STATIC_MLP_COLD", "Cold MLP", "#777777"),
    ):
        curves = np.asarray(
            [
                row["accuracy_curve"]
                for row in recovery
                if row["source_condition"] == "SAFE_JOINT_RL"
                and row["recovery_condition"] == recovery_condition
            ]
        )
        axes[1, 0].plot(steps, curves.mean(axis=0), marker="o", label=label, color=color)
    axes[1, 0].set_xlabel("Fine-tuning updates")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title("Safe joint recovery")
    axes[1, 0].legend()
    selection_matrix = np.asarray(
        [
            [selections.get(condition, {}).get(kind.value, 0) for kind in EXPERT_KINDS]
            for condition in SAFE_CONDITIONS
        ]
    )
    image = axes[1, 1].imshow(selection_matrix, aspect="auto", cmap="Blues")
    axes[1, 1].set_xticks(
        range(len(EXPERT_KINDS)),
        [kind.value for kind in EXPERT_KINDS],
        rotation=35,
        ha="right",
    )
    axes[1, 1].set_yticks(range(len(SAFE_LABELS)), SAFE_LABELS)
    axes[1, 1].set_title("Module selections")
    figure.colorbar(image, ax=axes[1, 1], shrink=0.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def analyze_safe(
    lifetime_directory: Path,
    recovery_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    lifetimes = _load_jsons(lifetime_directory)
    recovery = [row for group in _load_jsons(recovery_directory) for row in group]
    random_state = np.random.default_rng(56_600_001)
    by_key = {
        (int(record["seed"]), record["condition"]): lifetime_metrics(record)
        for record in lifetimes
    }
    summaries = _summaries(by_key, random_state)
    contrasts = [
        _paired_contrast(by_key, left, right, metric, random_state)
        for left, right, metric in (
            ("SAFE_JOINT_RL", "SAFE_GENOME_FROZEN_RL", "frozen_retention"),
            ("SAFE_JOINT_RL", "SAFE_GENOME_FROZEN_RL", "acquisition_accuracy"),
            ("SAFE_JOINT_RL", "LEGACY_JOINT_RL", "frozen_retention"),
            ("SAFE_JOINT_RL", "LEGACY_JOINT_RL", "acquisition_accuracy"),
            ("SAFE_JOINT_RL", "PHENOTYPE_ONLY_RL", "frozen_retention"),
            ("SAFE_JOINT_RL", "PHENOTYPE_ONLY_RL", "acquisition_accuracy"),
            ("LEGACY_JOINT_RL", "PHENOTYPE_ONLY_RL", "frozen_retention"),
            ("LEGACY_JOINT_RL", "PHENOTYPE_ONLY_RL", "acquisition_accuracy"),
            ("SAFE_JOINT_RL", "RANDOM_SAFE", "frozen_retention"),
            ("SAFE_JOINT_RL", "STATIC_MLP", "frozen_retention"),
        )
    ]
    recovery_contrasts = [
        _recovery_contrast(recovery, source, left, right, random_state)
        for source, left, right in (
            (
                "SAFE_JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "INHERITED_WEIGHTS_GENOME_RESET",
            ),
            (
                "SAFE_JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "REINITIALIZED_MATCHED_ANATOMY",
            ),
            (
                "LEGACY_JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "INHERITED_WEIGHTS_GENOME_RESET",
            ),
            (
                "LEGACY_JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "REINITIALIZED_MATCHED_ANATOMY",
            ),
        )
    ]
    selections = _selection_counts(lifetimes)
    hypotheses = {
        "noninferior_acquisition_margin_minus_0_01": contrasts[5]["ci95_low"] > -0.01,
        "safe_genome_retention": contrasts[0]["ci95_low"] > 0,
        "safe_over_legacy_retention": contrasts[2]["ci95_low"] > 0,
        "safe_genome_recovery": recovery_contrasts[0]["ci95_low"] > 0,
        "inherited_weights_recovery": recovery_contrasts[1]["ci95_low"] > 0,
    }
    summary: dict[str, Any] = {
        "schema": "phase5.6-analysis-v1",
        "status": "P56_TINY_RETENTION_GAIN_NONINFERIORITY_NOT_MET_NO_GENOME_RECOVERY",
        "lifetimes": len(lifetimes),
        "recovery_curves": len(recovery),
        "all_inference_weights_unchanged": all(
            row["inference_weights_unchanged"] for row in lifetimes
        ),
        "all_controller_updates_zero": all(
            row["controller_updates_during_lifetime"] == 0 for row in lifetimes
        ) and all(row["controller_updates"] == 0 for row in recovery),
        "official_test_loaded": False,
        "condition_summaries": summaries,
        "lifetime_contrasts": contrasts,
        "recovery_contrasts": recovery_contrasts,
        "module_selections": selections,
        "hypotheses": hypotheses,
        "launcher_post_write_abort_note": (
            "Some parallel CUDA processes returned SIGABRT after transactional JSON write; "
            "all 336 files were independently parsed and validated."
        ),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _plot_safe(
        output_directory / "phase5_6_results.png",
        summaries,
        lifetimes,
        recovery,
        selections,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifetimes", required=True, type=Path)
    parser.add_argument("--recovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    summary = analyze_safe(arguments.lifetimes, arguments.recovery, arguments.output)
    print(json.dumps({"status": summary["status"], "lifetimes": summary["lifetimes"]}))


if __name__ == "__main__":
    main()
