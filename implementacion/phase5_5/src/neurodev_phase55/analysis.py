"""Analisis confirmatorio de Phase 5.5 a nivel de vida completa."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neurodev_phase55.modules import EXPERT_KINDS

CONDITION_ORDER: tuple[str, ...] = (
    "JOINT_RL",
    "GENOME_FROZEN_RL",
    "PHENOTYPE_ONLY_RL",
    "MYOPIC_SEVEN",
    "LEGACY_MYOPIC_FOUR",
    "RANDOM_SAFE",
    "STATIC_MLP",
)


def _load_jsons(directory: Path) -> list[Any]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]


def _forgetting(matrix: list[list[float]]) -> float:
    final = matrix[-1]
    values = []
    for task_index, final_accuracy in enumerate(final):
        peak = max(row[task_index] for row in matrix if task_index < len(row))
        values.append(peak - final_accuracy)
    return float(sum(values) / len(values))


def lifetime_metrics(record: dict[str, Any]) -> dict[str, float]:
    acquisition = record["pass_1_acquisition"]
    inference = record["pass_2_frozen_inference"]
    return {
        "acquisition_accuracy": float(
            statistics.mean(task["final_accuracy"] for task in acquisition)
        ),
        "adaptation_gain": float(
            statistics.mean(
                task["final_accuracy"] - task["initial_accuracy"]
                for task in acquisition
            )
        ),
        "frozen_retention": float(statistics.mean(task["accuracy"] for task in inference)),
        "forgetting": _forgetting(record["accuracy_matrix"]),
        "parameters": float(record["final_parameters"]),
        "branches": float(len(record["final_anatomy"])),
        "wall_seconds": float(record["wall_seconds"]),
        "genome_l1": float(sum(abs(value) for value in record["final_genome"])),
    }


def _bootstrap_mean(
    values: np.ndarray, random_state: np.random.Generator, samples: int = 20_000
) -> tuple[float, float, float]:
    draws = random_state.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def _paired_contrast(
    by_key: dict[tuple[int, str], dict[str, float]],
    left: str,
    right: str,
    metric: str,
    random_state: np.random.Generator,
) -> dict[str, Any]:
    seeds = sorted(seed for seed, condition in by_key if condition == left)
    effects = np.asarray(
        [by_key[(seed, left)][metric] - by_key[(seed, right)][metric] for seed in seeds]
    )
    mean, low, high = _bootstrap_mean(effects, random_state)
    return {
        "left": left,
        "right": right,
        "metric": metric,
        "paired_lifetimes": len(effects),
        "mean_effect": mean,
        "ci95_low": low,
        "ci95_high": high,
        "positive_fraction": float((effects > 0).mean()),
        "effects_by_seed": {
            str(seed): float(effect)
            for seed, effect in zip(seeds, effects, strict=True)
        },
    }


def _recovery_by_seed(
    records: list[dict[str, Any]], source: str, recovery: str
) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for record in records:
        if record["source_condition"] == source and record["recovery_condition"] == recovery:
            grouped[int(record["seed"])].append(float(record["accuracy_auc"]))
    return {seed: statistics.mean(values) for seed, values in grouped.items()}


def _recovery_contrast(
    records: list[dict[str, Any]],
    source: str,
    left: str,
    right: str,
    random_state: np.random.Generator,
) -> dict[str, Any]:
    left_values = _recovery_by_seed(records, source, left)
    right_values = _recovery_by_seed(records, source, right)
    seeds = sorted(set(left_values) & set(right_values))
    effects = np.asarray([left_values[seed] - right_values[seed] for seed in seeds])
    mean, low, high = _bootstrap_mean(effects, random_state)
    return {
        "source_condition": source,
        "left": left,
        "right": right,
        "paired_lifetimes": len(seeds),
        "mean_auc_effect": mean,
        "ci95_low": low,
        "ci95_high": high,
        "positive_fraction": float((effects > 0).mean()),
    }


def _condition_summary(
    by_key: dict[tuple[int, str], dict[str, float]],
    random_state: np.random.Generator,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for condition in CONDITION_ORDER:
        rows = [values for (seed, name), values in by_key.items() if name == condition]
        condition_metrics: dict[str, Any] = {"lifetimes": len(rows)}
        for metric in rows[0]:
            values = np.asarray([row[metric] for row in rows])
            mean, low, high = _bootstrap_mean(values, random_state)
            condition_metrics[metric] = {
                "mean": mean,
                "standard_deviation": float(values.std(ddof=1)),
                "ci95_low": low,
                "ci95_high": high,
            }
        output[condition] = condition_metrics
    return output


def _selection_counts(lifetimes: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for lifetime in lifetimes:
        counts[lifetime["condition"]].update(
            task["selected_kind"] for task in lifetime["pass_1_acquisition"]
        )
    return {condition: dict(counter) for condition, counter in counts.items()}


def _plot(
    output: Path,
    summaries: dict[str, dict[str, Any]],
    lifetimes: list[dict[str, Any]],
    recovery: list[dict[str, Any]],
    selections: dict[str, dict[str, int]],
) -> None:
    labels = ("Joint", "Genome frozen", "Phenotype", "Myopic-7", "Legacy-4", "Random", "MLP")
    colors = ("#2a6fbb", "#73a4d4", "#45a778", "#8f73bd", "#b095d0", "#dd8b3c", "#777777")
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    means = [summaries[name]["frozen_retention"]["mean"] for name in CONDITION_ORDER]
    lows = [summaries[name]["frozen_retention"]["ci95_low"] for name in CONDITION_ORDER]
    highs = [summaries[name]["frozen_retention"]["ci95_high"] for name in CONDITION_ORDER]
    axes[0, 0].bar(labels, means, color=colors)
    axes[0, 0].errorbar(
        range(len(means)), means, yerr=(np.asarray(means) - lows, np.asarray(highs) - means),
        fmt="none", ecolor="black", capsize=3,
    )
    axes[0, 0].set_ylim(0.75, 1.0)
    axes[0, 0].set_title("Pass 2: frozen retention (95% bootstrap CI)")
    axes[0, 0].tick_params(axis="x", rotation=28)
    for condition, label, color in zip(CONDITION_ORDER, labels, colors, strict=True):
        rows = [lifetime_metrics(row) for row in lifetimes if row["condition"] == condition]
        axes[0, 1].scatter(
            [row["acquisition_accuracy"] for row in rows],
            [row["frozen_retention"] for row in rows],
            label=label,
            color=color,
            alpha=0.75,
        )
    axes[0, 1].set_xlabel("Pass 1 mean acquisition")
    axes[0, 1].set_ylabel("Pass 2 frozen retention")
    axes[0, 1].set_title("Acquisition-retention trade-off")
    axes[0, 1].legend(fontsize=8, ncol=2)
    steps = np.asarray((0, 4, 8, 16, 24, 32, 48))
    for recovery_condition, label, color in (
        ("INHERITED_WEIGHTS_GENOME", "Inherited", "#2a6fbb"),
        ("INHERITED_WEIGHTS_GENOME_RESET", "Genome reset", "#45a778"),
        ("REINITIALIZED_MATCHED_ANATOMY", "Reinitialized", "#dd8b3c"),
        ("STATIC_MLP_COLD", "Cold MLP", "#777777"),
    ):
        curves = np.asarray(
            [
                row["accuracy_curve"]
                for row in recovery
                if row["source_condition"] == "JOINT_RL"
                and row["recovery_condition"] == recovery_condition
            ]
        )
        axes[1, 0].plot(steps, curves.mean(axis=0), marker="o", label=label, color=color)
        axes[1, 0].fill_between(
            steps,
            curves.mean(axis=0) - curves.std(axis=0) / np.sqrt(len(curves)),
            curves.mean(axis=0) + curves.std(axis=0) / np.sqrt(len(curves)),
            color=color,
            alpha=0.15,
        )
    axes[1, 0].set_xlabel("Fine-tuning updates")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title("Pass 3: recovery from JOINT_RL organism")
    axes[1, 0].legend()
    selection_matrix = np.asarray(
        [
            [selections.get(condition, {}).get(kind.value, 0) for kind in EXPERT_KINDS]
            for condition in CONDITION_ORDER
        ]
    )
    image = axes[1, 1].imshow(selection_matrix, aspect="auto", cmap="Blues")
    axes[1, 1].set_xticks(
        range(len(EXPERT_KINDS)),
        [kind.value for kind in EXPERT_KINDS],
        rotation=35,
        ha="right",
    )
    axes[1, 1].set_yticks(range(len(labels)), labels)
    axes[1, 1].set_title("Phenotype selections across canonical lifetimes")
    figure.colorbar(image, ax=axes[1, 1], shrink=0.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def analyze(
    lifetime_directory: Path,
    recovery_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    lifetimes = _load_jsons(lifetime_directory)
    recovery_nested = _load_jsons(recovery_directory)
    recovery = [row for group in recovery_nested for row in group]
    random_state = np.random.default_rng(55_500_001)
    by_key = {
        (int(record["seed"]), record["condition"]): lifetime_metrics(record)
        for record in lifetimes
    }
    summaries = _condition_summary(by_key, random_state)
    lifetime_contrasts = [
        _paired_contrast(by_key, left, right, metric, random_state)
        for left, right, metric in (
            ("JOINT_RL", "GENOME_FROZEN_RL", "frozen_retention"),
            ("JOINT_RL", "PHENOTYPE_ONLY_RL", "frozen_retention"),
            ("PHENOTYPE_ONLY_RL", "LEGACY_MYOPIC_FOUR", "frozen_retention"),
            ("JOINT_RL", "RANDOM_SAFE", "frozen_retention"),
            ("JOINT_RL", "STATIC_MLP", "frozen_retention"),
            ("JOINT_RL", "GENOME_FROZEN_RL", "acquisition_accuracy"),
            ("JOINT_RL", "PHENOTYPE_ONLY_RL", "acquisition_accuracy"),
            ("MYOPIC_SEVEN", "LEGACY_MYOPIC_FOUR", "frozen_retention"),
        )
    ]
    recovery_contrasts = [
        _recovery_contrast(
            recovery,
            source,
            left,
            right,
            random_state,
        )
        for source, left, right in (
            (
                "JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "REINITIALIZED_MATCHED_ANATOMY",
            ),
            (
                "JOINT_RL",
                "INHERITED_WEIGHTS_GENOME",
                "INHERITED_WEIGHTS_GENOME_RESET",
            ),
            (
                "PHENOTYPE_ONLY_RL",
                "INHERITED_WEIGHTS_GENOME",
                "REINITIALIZED_MATCHED_ANATOMY",
            ),
            (
                "STATIC_MLP",
                "INHERITED_WEIGHTS_GENOME",
                "STATIC_MLP_COLD",
            ),
        )
    ]
    selections = _selection_counts(lifetimes)
    hypotheses = {
        "H_genome_retention": lifetime_contrasts[0]["ci95_low"] > 0,
        "H_joint_over_phenotype_retention": lifetime_contrasts[1]["ci95_low"] > 0,
        "H_learned_over_legacy_retention": lifetime_contrasts[2]["ci95_low"] > 0,
        "H_joint_over_random_retention": lifetime_contrasts[3]["ci95_low"] > 0,
        "H_joint_over_static_retention": lifetime_contrasts[4]["ci95_low"] > 0,
        "H_genome_recovery": recovery_contrasts[1]["ci95_low"] > 0,
        "H_inherited_weights_recovery": recovery_contrasts[0]["ci95_low"] > 0,
    }
    summary: dict[str, Any] = {
        "schema": "phase5.5-analysis-v1",
        "lifetimes": len(lifetimes),
        "recovery_files": len(recovery_nested),
        "recovery_curves": len(recovery),
        "all_inference_weights_unchanged": all(
            record["inference_weights_unchanged"] for record in lifetimes
        ),
        "all_controller_updates_zero": all(
            record["controller_updates_during_lifetime"] == 0 for record in lifetimes
        ) and all(record["controller_updates"] == 0 for record in recovery),
        "official_test_loaded": False,
        "condition_summaries": summaries,
        "lifetime_contrasts": lifetime_contrasts,
        "recovery_contrasts": recovery_contrasts,
        "module_selections": selections,
        "hypotheses": hypotheses,
        "status": "P55_MIXED_JOINT_CONTROL_EVIDENCE",
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = output_directory / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot(output_directory / "phase5_5_results.png", summaries, lifetimes, recovery, selections)
    return summary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifetimes", required=True, type=Path)
    parser.add_argument("--recovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    result = analyze(arguments.lifetimes, arguments.recovery, arguments.output)
    print(json.dumps({"status": result["status"], "lifetimes": result["lifetimes"]}))


if __name__ == "__main__":
    main()
