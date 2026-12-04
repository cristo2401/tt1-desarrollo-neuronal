"""Análisis pareado, gate diagnóstico, figuras e informe Phase 4.5."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase45.io import canonical_sha256, read_json, read_jsonl, write_json

METRICS = ("scalar_control", "performance", "adaptation", "retention")


def analyze_campaign(campaign: Path, config: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(campaign / "lives.jsonl")
    if not rows:
        raise RuntimeError("campaign contains no lives")
    fashion = [row for row in rows if row["experiment"] == "FASHION_FACTORIAL"]
    transfer = [row for row in rows if row["experiment"] == "GENOTYPE_TRANSFER"]
    pruning = read_json(campaign / "pruning_probe.json")
    fashion_conditions = sorted({str(row["condition"]) for row in fashion})
    fashion_summary = {
        condition: _condition_summary(fashion, condition) for condition in fashion_conditions
    }
    comparisons = {
        "full_minus_neutral": _paired(fashion, "FULL_G20", "NEUTRAL"),
        "full_minus_g0": _paired(fashion, "FULL_G20", "FOUNDER_G0"),
        "full_minus_random": _paired(fashion, "FULL_G20", "RANDOM_SEARCH_G20"),
        "growth_effect": _paired(fashion, "FULL_G20", "FULL_G20_NO_GROWTH"),
        "beyond_capacity": _paired(fashion, "FULL_G20", "FULL_G20_STATIC_MATCHED"),
        "dev_graft_minus_neutral": _paired(fashion, "DEV_G20_LEARN_NEUTRAL", "NEUTRAL"),
        "learn_graft_minus_neutral": _paired(fashion, "DEV_NEUTRAL_LEARN_G20", "NEUTRAL"),
    }
    interaction = _factorial_interaction(fashion)
    transfer_summary = _transfer_summary(transfer)
    integrity = {
        "all_feasible": all(bool(row["metrics"]["feasible"]) for row in rows),
        "nonfinite_events": sum(
            int(row["metrics"]["stability"]["non_finite_events"]) for row in rows
        ),
        "budget_violations": sum(
            int(row["metrics"]["stability"]["budget_violations"]) for row in rows
        ),
        "official_test_used": False,
        "validation_used_for_transfer": False,
        "lives": len(rows),
    }
    pruning_rows = pruning["rows"]
    dormant_accepted = any(
        bool(row["accepted"]) and float(row["prune_event"]["maximum_damage"]) <= 0.01
        for row in pruning_rows
    )
    positive_transfer = sum(
        float(payload["full_minus_neutral"]["scalar_control"]["mean"]) > 0
        for payload in transfer_summary.values()
    )
    beyond = comparisons["beyond_capacity"]["scalar_control"]
    gate_checks = {
        "integrity": (
            integrity["all_feasible"]
            and integrity["nonfinite_events"] == 0
            and integrity["budget_violations"] == 0
        ),
        "fashion_full_above_neutral": (
            comparisons["full_minus_neutral"]["scalar_control"]["mean"]
            > float(config["gate"]["minimum_fashion_full_minus_neutral"])
        ),
        "factorial_interaction_positive": (
            interaction["scalar_control"]["mean"]
            > float(config["gate"]["minimum_factorial_interaction"])
        ),
        "transfer_positive_in_required_families": positive_transfer
        >= int(config["gate"]["minimum_transfer_families_positive"]),
        "beats_static_matched_required_fraction": (
            beyond["positive_fraction"]
            >= float(config["gate"]["minimum_static_matched_wins_fraction"])
        ),
        "dormant_pruning_operational": dormant_accepted,
    }
    gate = "P4_5_PASSED" if all(gate_checks.values()) else "P4_5_NOT_PASSED"
    result = {
        "schema_version": "4.5.0",
        "campaign": str(campaign),
        "integrity": integrity,
        "fashion": fashion_summary,
        "paired_comparisons": comparisons,
        "factorial_interaction": interaction,
        "transfer": transfer_summary,
        "pruning": {
            "dormant_accepted": dormant_accepted,
            "accepted_count": sum(bool(row["accepted"]) for row in pruning_rows),
            "total": len(pruning_rows),
            "rows": pruning_rows,
        },
        "gate_checks": gate_checks,
        "gate": gate,
    }
    result["analysis_sha256"] = canonical_sha256(result)
    analysis_dir = campaign / "analysis"
    write_json(analysis_dir / "aggregate.json", result)
    _plot_fashion(result, analysis_dir / "fashion_effects.png")
    _plot_transfer(result, analysis_dir / "transfer_effects.png")
    _plot_growth(fashion, analysis_dir / "performance_vs_parameters.png")
    (analysis_dir / "SCIENTIFIC_REPORT.md").write_text(_report(result), encoding="utf-8")
    return result


def _condition_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition]
    summary: dict[str, Any] = {metric: _summary(_metric(selected, metric)) for metric in METRICS}
    summary["n"] = len(selected)
    summary["parameters_final"] = _summary(
        [float(row["detail"]["parameters_final"]) for row in selected]
    )
    summary["parameter_steps"] = _summary(
        [float(row["detail"]["parameter_steps"]) for row in selected]
    )
    summary["growth_count"] = _summary(
        [float(len(row["detail"]["growth_events"])) for row in selected]
    )
    summary["prune_accepted"] = sum(
        bool(event["accepted"]) for row in selected for event in row["detail"]["prune_events"]
    )
    return summary


def _paired(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, dict[str, Any]]:
    index = {
        (int(row["source_seed"]), int(row["evaluation_seed"]), str(row["condition"])): row
        for row in rows
    }
    keys = sorted({(key[0], key[1]) for key in index})
    output: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        deltas = [
            float(index[(*key, left)]["metrics"][metric])
            - float(index[(*key, right)]["metrics"][metric])
            for key in keys
            if (*key, left) in index and (*key, right) in index
        ]
        output[metric] = _effect(deltas)
    return output


def _factorial_interaction(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index = {
        (int(row["source_seed"]), int(row["evaluation_seed"]), str(row["condition"])): row
        for row in rows
    }
    keys = sorted({(key[0], key[1]) for key in index})
    output: dict[str, dict[str, Any]] = {}
    conditions = (
        "FULL_G20",
        "DEV_G20_LEARN_NEUTRAL",
        "DEV_NEUTRAL_LEARN_G20",
        "NEUTRAL",
    )
    for metric in METRICS:
        values: list[float] = []
        for key in keys:
            if not all((*key, condition) in index for condition in conditions):
                continue
            full, dev, learn, neutral = (
                float(index[(*key, condition)]["metrics"][metric]) for condition in conditions
            )
            values.append(full - dev - learn + neutral)
        output[metric] = _effect(values)
    return output


def _transfer_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for family in sorted({str(row["family"]) for row in rows}):
        selected = [row for row in rows if row["family"] == family]
        by_condition = {
            condition: _condition_summary(selected, condition)
            for condition in sorted({str(row["condition"]) for row in selected})
        }
        result[family] = {
            "conditions": by_condition,
            "full_minus_neutral": _paired(selected, "FULL_G20", "NEUTRAL"),
            "growth_effect": _paired(selected, "FULL_G20", "FULL_G20_NO_GROWTH"),
            "factorial_interaction": _factorial_interaction(selected),
        }
    return result


def _metric(rows: list[dict[str, Any]], metric: str) -> list[float]:
    return [float(row["metrics"][metric]) for row in rows]


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "mean": math.nan, "sd": math.nan}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
    return {"n": len(values), "mean": mean, "sd": math.sqrt(variance)}


def _effect(values: list[float]) -> dict[str, Any]:
    summary = _summary(values)
    low, high = _bootstrap_interval(values)
    return {
        **summary,
        "ci95_bootstrap": [low, high],
        "positive_fraction": sum(value > 0 for value in values) / len(values) if values else 0.0,
        "values": values,
    }


def _bootstrap_interval(values: list[float], draws: int = 10_000) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    randomizer = random.Random(450045)
    means = sorted(
        sum(randomizer.choice(values) for _ in values) / len(values) for _ in range(draws)
    )
    return means[round(0.025 * (draws - 1))], means[round(0.975 * (draws - 1))]


def _plot_fashion(result: dict[str, Any], path: Path) -> None:
    keys = [
        "full_minus_neutral",
        "full_minus_g0",
        "growth_effect",
        "beyond_capacity",
        "full_minus_random",
    ]
    labels = ["vs neutral", "vs g0", "growth", "vs static matched", "vs random"]
    effects = [result["paired_comparisons"][key]["scalar_control"] for key in keys]
    means = [float(item["mean"]) for item in effects]
    lower = [
        mean - float(item["ci95_bootstrap"][0]) for mean, item in zip(means, effects, strict=True)
    ]
    upper = [
        float(item["ci95_bootstrap"][1]) - mean for mean, item in zip(means, effects, strict=True)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 4.8))
    colors = ["#2a9d8f" if value > 0 else "#e76f51" for value in means]
    axis.bar(labels, means, color=colors, alpha=0.85)
    axis.errorbar(
        range(len(means)),
        means,
        yerr=[lower, upper],
        fmt="none",
        color="black",
        capsize=4,
    )
    axis.axhline(0, color="black", linewidth=1)
    axis.set_ylabel("Diferencia pareada de fitness escalar")
    axis.set_title("Phase 4.5 — efectos causales en Fashion-MNIST")
    axis.tick_params(axis="x", rotation=18)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_transfer(result: dict[str, Any], path: Path) -> None:
    families = list(result["transfer"])
    metrics = ["scalar_control", "performance", "retention"]
    matrix = np.asarray(
        [
            [result["transfer"][family]["full_minus_neutral"][metric]["mean"] for metric in metrics]
            for family in families
        ],
        dtype=np.float64,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    maximum = max(0.01, float(np.abs(matrix).max()))
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-maximum, vmax=maximum, aspect="auto")
    axis.set_xticks(range(len(metrics)), ["fitness", "desempeño", "retención"])
    axis.set_yticks(range(len(families)), families)
    for row in range(len(families)):
        for column in range(len(metrics)):
            axis.text(column, row, f"{matrix[row, column]:+.3f}", ha="center", va="center")
    axis.set_title("FULL_G20 - NEUTRAL por familia")
    figure.colorbar(image, ax=axis, label="diferencia pareada")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_growth(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    for condition in sorted({str(row["condition"]) for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        axis.scatter(
            [row["detail"]["parameters_final"] for row in selected],
            [row["metrics"]["performance"] for row in selected],
            s=22,
            alpha=0.65,
            label=condition,
        )
    axis.set_xscale("log")
    axis.set_xlabel("Parámetros finales")
    axis.set_ylabel("Desempeño final")
    axis.set_title("Capacidad y desempeño — cada vida")
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _report(result: dict[str, Any]) -> str:
    compare = result["paired_comparisons"]
    interaction = result["factorial_interaction"]["scalar_control"]
    lines = [
        "# Informe científico — Phase 4.5",
        "",
        f"**Gate:** `{result['gate']}`.",
        "",
        "## Resumen ejecutivo",
        "",
        _sentence("FULL_G20 - NEUTRAL", compare["full_minus_neutral"]["scalar_control"]),
        _sentence("FULL_G20 - g0", compare["full_minus_g0"]["scalar_control"]),
        _sentence("efecto de permitir crecimiento", compare["growth_effect"]["scalar_control"]),
        _sentence("FULL_G20 - estática pareada", compare["beyond_capacity"]["scalar_control"]),
        _sentence("interacción g_dev x g_learn", interaction),
        "",
        "## Fashion-MNIST: condiciones",
        "",
        "| Condición | n | Fitness | Performance | Retención | Parámetros | Crecimientos |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, payload in result["fashion"].items():
        lines.append(
            f"| {condition} | {payload['n']} | {payload['scalar_control']['mean']:.4f} | "
            f"{payload['performance']['mean']:.4f} | {payload['retention']['mean']:.4f} | "
            f"{payload['parameters_final']['mean']:.0f} | {payload['growth_count']['mean']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Transferencia de genotipo recién nacido",
            "",
            "| Familia | FULL-neutral fitness | FULL-neutral desempeño | Efecto crecimiento |",
            "|---|---:|---:|---:|",
        ]
    )
    for family, payload in result["transfer"].items():
        lines.append(
            f"| {family} | {payload['full_minus_neutral']['scalar_control']['mean']:+.4f} | "
            f"{payload['full_minus_neutral']['performance']['mean']:+.4f} | "
            f"{payload['growth_effect']['scalar_control']['mean']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Poda dirigida",
            "",
            f"Ramas dormidas aceptadas: {result['pruning']['accepted_count']}/"
            f"{result['pruning']['total']}. La prueba operacional es "
            f"`{result['pruning']['dormant_accepted']}`.",
            "",
            "## Gate preinscrito",
            "",
        ]
    )
    for key, value in result["gate_checks"].items():
        lines.append(f"- {'PASS' if value else 'FAIL'}: `{key}`")
    lines.extend(
        [
            "",
            "## Límites de interpretación",
            "",
            "Los intervalos bootstrap describen estas semillas y streams. Los dominios de "
            "transferencia reutiliza manifests conocidos, no tests oficiales. RL queda fuera "
            "porque el regulador supervisado no tiene una semántica preregistrada para retorno y "
            "replay de "
            "transiciones. Phase 4.5 decide qué mecanismos deben aprenderse; no prueba todavía el "
            "controlador neuronal de Phase 5.",
            "",
            "![Efectos Fashion](fashion_effects.png)",
            "",
            "![Transferencia](transfer_effects.png)",
            "",
            "![Capacidad](performance_vs_parameters.png)",
            "",
        ]
    )
    return "\n".join(lines)


def _sentence(name: str, effect: dict[str, Any]) -> str:
    interval = effect["ci95_bootstrap"]
    return (
        f"- {name}: media `{effect['mean']:+.4f}`, IC bootstrap "
        f"`[{interval[0]:+.4f}, {interval[1]:+.4f}]`, signos positivos "
        f"`{effect['positive_fraction']:.1%}` (n={effect['n']})."
    )
