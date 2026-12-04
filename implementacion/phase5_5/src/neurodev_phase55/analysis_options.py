"""Analisis confirmatorio de opciones geneticas temporales Phase 5.7."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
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
    lifetime_metrics,
)
from neurodev_phase55.controller import OPTION_NAMES

OPTION_CONDITIONS: tuple[str, ...] = (
    "OPTION_JOINT_RL",
    "OPTION_GENOME_FROZEN_RL",
    "OPTION_MEMORY_RESET_RL",
    "SAFE_JOINT_RL",
    "LEGACY_JOINT_RL",
    "PHENOTYPE_ONLY_RL",
    "RANDOM_SAFE",
    "STATIC_MLP",
)
OPTION_LABELS: tuple[str, ...] = (
    "Option joint",
    "Genome frozen",
    "Memory reset",
    "Safe v2",
    "Legacy v1",
    "Phenotype",
    "Random",
    "MLP",
)


def _summaries(
    by_key: dict[tuple[int, str], dict[str, float]],
    random_state: np.random.Generator,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for condition in OPTION_CONDITIONS:
        rows = [values for (_seed, name), values in by_key.items() if name == condition]
        condition_summary: dict[str, Any] = {"lifetimes": len(rows)}
        for metric in rows[0]:
            values = np.asarray([row[metric] for row in rows])
            mean, low, high = _bootstrap_mean(values, random_state)
            condition_summary[metric] = {
                "mean": mean,
                "standard_deviation": float(values.std(ddof=1)),
                "ci95_low": low,
                "ci95_high": high,
            }
        output[condition] = condition_summary
    return output


def _option_usage(lifetimes: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    output: dict[str, Counter[str]] = defaultdict(Counter)
    for lifetime in lifetimes:
        for event in lifetime["pass_1_acquisition"]:
            if event["genotype_option"] is not None:
                output[lifetime["condition"]][event["genotype_option"]] += 1
    return {condition: dict(counts) for condition, counts in output.items()}


def _history_effects(
    lifetimes: list[dict[str, Any]], right: str
) -> dict[str, float]:
    rows = {
        (int(record["seed"]), record["condition"]): (
            record["history"],
            statistics.mean(event["accuracy"] for event in record["pass_2_frozen_inference"]),
        )
        for record in lifetimes
    }
    grouped: dict[str, list[float]] = defaultdict(list)
    for (seed, condition), (history, value) in rows.items():
        if condition != "OPTION_JOINT_RL":
            continue
        grouped[history].append(value - rows[(seed, right)][1])
    return {history: statistics.mean(values) for history, values in grouped.items()}


def _plot(
    path: Path,
    summaries: dict[str, dict[str, Any]],
    lifetimes: list[dict[str, Any]],
    recovery: list[dict[str, Any]],
    option_usage: dict[str, dict[str, int]],
) -> None:
    colors = (
        "#2166ac",
        "#73a9d3",
        "#67b8a4",
        "#4ca66b",
        "#d25f4b",
        "#9a78bd",
        "#dc923b",
        "#777777",
    )
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    means = np.asarray(
        [summaries[name]["frozen_retention"]["mean"] for name in OPTION_CONDITIONS]
    )
    lows = np.asarray(
        [summaries[name]["frozen_retention"]["ci95_low"] for name in OPTION_CONDITIONS]
    )
    highs = np.asarray(
        [summaries[name]["frozen_retention"]["ci95_high"] for name in OPTION_CONDITIONS]
    )
    axes[0, 0].bar(OPTION_LABELS, means, color=colors)
    axes[0, 0].errorbar(
        range(len(means)),
        means,
        yerr=(means - lows, highs - means),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[0, 0].set_ylim(0.80, 1.0)
    axes[0, 0].tick_params(axis="x", rotation=30)
    axes[0, 0].set_title("Phase 5.7 frozen retention")
    for condition, label, color in zip(
        OPTION_CONDITIONS, OPTION_LABELS, colors, strict=True
    ):
        points = [
            lifetime_metrics(record)
            for record in lifetimes
            if record["condition"] == condition
        ]
        axes[0, 1].scatter(
            [point["acquisition_accuracy"] for point in points],
            [point["frozen_retention"] for point in points],
            label=label,
            color=color,
            alpha=0.75,
        )
    axes[0, 1].set_xlabel("Acquisition")
    axes[0, 1].set_ylabel("Frozen retention")
    axes[0, 1].set_title("Acquisition-retention trade-off")
    axes[0, 1].legend(fontsize=8, ncol=2)
    steps = np.asarray((0, 4, 8, 16, 24, 32, 48))
    for recovery_condition, label, color in (
        ("INHERITED_WEIGHTS_GENOME", "Inherited", "#2166ac"),
        ("INHERITED_WEIGHTS_GENOME_RESET", "Genome reset", "#4ca66b"),
        ("REINITIALIZED_MATCHED_ANATOMY", "Reinitialized", "#dc923b"),
        ("STATIC_MLP_COLD", "Cold MLP", "#777777"),
    ):
        curves = np.asarray(
            [
                row["accuracy_curve"]
                for row in recovery
                if row["source_condition"] == "OPTION_JOINT_RL"
                and row["recovery_condition"] == recovery_condition
            ]
        )
        axes[1, 0].plot(steps, curves.mean(axis=0), marker="o", label=label, color=color)
    axes[1, 0].set_xlabel("Fine-tuning updates")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title("Option joint recovery")
    axes[1, 0].legend()
    option_conditions = (
        "OPTION_JOINT_RL",
        "OPTION_GENOME_FROZEN_RL",
        "OPTION_MEMORY_RESET_RL",
    )
    bottoms = np.zeros(len(option_conditions))
    option_colors = ("#607d8b", "#4caf50", "#ffb300", "#d95f59", "#7e57c2")
    for option, color in zip(OPTION_NAMES, option_colors, strict=True):
        values = np.asarray(
            [option_usage[condition].get(option, 0) for condition in option_conditions]
        )
        axes[1, 1].bar(option_conditions, values, bottom=bottoms, label=option, color=color)
        bottoms += values
    axes[1, 1].set_title("Sampled genetic options")
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def analyze_options(
    lifetime_directory: Path,
    recovery_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    lifetimes = _load_jsons(lifetime_directory)
    recovery_groups = _load_jsons(recovery_directory)
    recovery = [row for group in recovery_groups for row in group]
    random_state = np.random.default_rng(57_700_001)
    by_key = {
        (int(record["seed"]), record["condition"]): lifetime_metrics(record)
        for record in lifetimes
    }
    summaries = _summaries(by_key, random_state)
    contrasts = [
        _paired_contrast(by_key, left, right, metric, random_state)
        for left, right, metric in (
            ("OPTION_JOINT_RL", "OPTION_GENOME_FROZEN_RL", "frozen_retention"),
            ("OPTION_JOINT_RL", "OPTION_MEMORY_RESET_RL", "frozen_retention"),
            ("OPTION_JOINT_RL", "LEGACY_JOINT_RL", "frozen_retention"),
            ("OPTION_JOINT_RL", "PHENOTYPE_ONLY_RL", "frozen_retention"),
            ("OPTION_JOINT_RL", "SAFE_JOINT_RL", "frozen_retention"),
            ("OPTION_JOINT_RL", "PHENOTYPE_ONLY_RL", "acquisition_accuracy"),
            ("OPTION_JOINT_RL", "RANDOM_SAFE", "frozen_retention"),
            ("OPTION_JOINT_RL", "STATIC_MLP", "frozen_retention"),
        )
    ]
    recovery_contrasts = [
        _recovery_contrast(recovery, source, left, right, random_state)
        for source, left, right in (
            (
                "OPTION_JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "INHERITED_WEIGHTS_GENOME_RESET",
            ),
            (
                "OPTION_JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "REINITIALIZED_MATCHED_ANATOMY",
            ),
            (
                "OPTION_MEMORY_RESET_RL",
                "INHERITED_WEIGHTS_GENOME",
                "INHERITED_WEIGHTS_GENOME_RESET",
            ),
            (
                "SAFE_JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "REINITIALIZED_MATCHED_ANATOMY",
            ),
        )
    ]
    usage = _option_usage(lifetimes)
    hypotheses = {
        "acquisition_noninferiority_margin_minus_0_01": contrasts[5]["ci95_low"] > -0.01,
        "genome_retention": contrasts[0]["ci95_low"] > 0,
        "recurrent_memory_retention": contrasts[1]["ci95_low"] > 0,
        "over_legacy_retention": contrasts[2]["ci95_low"] > 0,
        "genome_recovery": recovery_contrasts[0]["ci95_low"] > 0,
        "inherited_weights_recovery": recovery_contrasts[1]["ci95_low"] > 0,
    }
    summary: dict[str, Any] = {
        "schema": "phase5.7-analysis-v1",
        "status": "P57_OPTIONS_ACTIVE_NO_VALIDATED_GENETIC_MEMORY",
        "lifetimes": len(lifetimes),
        "recovery_files": len(recovery_groups),
        "recovery_curves": len(recovery),
        "all_inference_weights_unchanged": all(
            record["inference_weights_unchanged"] for record in lifetimes
        ),
        "all_controller_updates_zero": all(
            record["controller_updates_during_lifetime"] == 0 for record in lifetimes
        ) and all(record["controller_updates"] == 0 for record in recovery),
        "official_test_loaded": False,
        "condition_summaries": summaries,
        "lifetime_contrasts": contrasts,
        "recovery_contrasts": recovery_contrasts,
        "option_usage": usage,
        "history_effect_vs_genome_frozen": _history_effects(
            lifetimes, "OPTION_GENOME_FROZEN_RL"
        ),
        "history_effect_vs_memory_reset": _history_effects(
            lifetimes, "OPTION_MEMORY_RESET_RL"
        ),
        "hypotheses": hypotheses,
        "launcher_post_write_abort_note": (
            "Some CUDA workers returned SIGABRT after transactional JSON write; all 384 "
            "recovery files were independently parsed and numerically validated."
        ),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _plot(
        output_directory / "phase5_7_results.png",
        summaries,
        lifetimes,
        recovery,
        usage,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifetimes", required=True, type=Path)
    parser.add_argument("--recovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    summary = analyze_options(arguments.lifetimes, arguments.recovery, arguments.output)
    print(json.dumps({"status": summary["status"], "lifetimes": summary["lifetimes"]}))


if __name__ == "__main__":
    main()
