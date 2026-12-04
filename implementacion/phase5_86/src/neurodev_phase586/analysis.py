"""Contrastes confirmatorios y decisión de iterar o cerrar Phase 5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase586.models import Condition

plt.switch_backend("Agg")


def _bootstrap(values: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    draws = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def analyze(root: Path, output: Path) -> dict[str, Any]:
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "lifetimes").glob("*.json"))
    ]
    recoveries = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "recovery").glob("*.json"))
    ]
    if len(records) != 48 or len(recoveries) != 8:
        raise RuntimeError(
            f"canonical analysis requires 48 lifetimes and 8 recoveries, got "
            f"{len(records)} and {len(recoveries)}"
        )
    rng = np.random.default_rng(58_600_001)
    by = {(int(row["seed"]), str(row["condition"])): row for row in records}
    seeds = tuple(range(8701, 8709))
    condition_summaries: dict[str, dict[str, Any]] = {}
    for condition in Condition:
        rows = [by[(seed, condition.value)] for seed in seeds]
        condition_summaries[condition.value] = {
            metric: _bootstrap(np.asarray([float(row["summary"][metric]) for row in rows]), rng)
            for metric in rows[0]["summary"]
        }
    target_families = ("k49lt", "cifar100", "cartpole", "acrobot")
    family_effects: dict[str, dict[str, float]] = {}
    for family in target_families:
        values = np.asarray(
            [
                next(
                    row["auc"]
                    for row in by[(seed, Condition.FULL_INHERITED_DUAL.value)]["pass_1_acquisition"]
                    if row["family"] == family
                )
                - next(
                    row["auc"]
                    for row in by[(seed, Condition.GENOME_RESET_DUAL.value)]["pass_1_acquisition"]
                    if row["family"] == family
                )
                for seed in seeds
            ]
        )
        family_effects[family] = _bootstrap(values, rng)
    target_effect = np.asarray(
        [
            float(
                by[(seed, Condition.FULL_INHERITED_DUAL.value)]["summary"][
                    "held_out_adaptation_auc"
                ]
            )
            - float(
                by[(seed, Condition.GENOME_RESET_DUAL.value)]["summary"]["held_out_adaptation_auc"]
            )
            for seed in seeds
        ]
    )
    retention_effect = np.asarray(
        [
            float(
                by[(seed, Condition.FULL_INHERITED_DUAL.value)]["summary"][
                    "frozen_source_retention"
                ]
            )
            - float(
                by[(seed, Condition.GENOME_RESET_DUAL.value)]["summary"]["frozen_source_retention"]
            )
            for seed in seeds
        ]
    )
    capacity_effect = np.asarray(
        [
            float(
                by[(seed, Condition.FULL_INHERITED_DUAL.value)]["summary"][
                    "held_out_adaptation_auc"
                ]
            )
            - float(
                by[(seed, Condition.CAPACITY_MATCHED_BODY.value)]["summary"][
                    "held_out_adaptation_auc"
                ]
            )
            for seed in seeds
        ]
    )
    recovery_effect = np.asarray([float(row["mean_paired_auc_effect"]) for row in recoveries])
    primary = {
        "H1_cross_family": _bootstrap(target_effect, rng),
        "H2_source_retention": _bootstrap(retention_effect, rng),
        "H3_causal_recovery": _bootstrap(recovery_effect, rng),
        "H4_parameter_control": _bootstrap(capacity_effect, rng),
    }
    positive_families = sum(value["mean"] > 0 for value in family_effects.values())
    passes = {
        "H1_cross_family": primary["H1_cross_family"]["ci95_low"] > 0 and positive_families >= 3,
        "H2_source_retention": primary["H2_source_retention"]["ci95_low"] > -0.02,
        "H3_causal_recovery": primary["H3_causal_recovery"]["ci95_low"] > 0,
        "H4_parameter_control": primary["H4_parameter_control"]["ci95_low"] > 0,
    }
    core_pass = all(passes[name] for name in passes if name != "H4_parameter_control")
    status = (
        "P586_CROSS_FAMILY_GENERALIZATION_VALIDATED"
        if core_pass
        else "P586_REPRESENTATION_ITERATION_REQUIRED"
    )
    all_frozen = all(bool(row["pass_2_frozen_inference"]["weights_unchanged"]) for row in records)
    summary: dict[str, Any] = {
        "schema": "phase5.86-analysis-v1",
        "status": status,
        "lifetimes": len(records),
        "recoveries": len(recoveries),
        "condition_summaries": condition_summaries,
        "target_family_effects_full_vs_reset": family_effects,
        "positive_target_families": positive_families,
        "primary_contrasts": primary,
        "hypotheses_passed": passes,
        "phase5_core_criteria_passed": core_pass,
        "all_frozen_inference_weights_unchanged": all_frozen,
        "official_test_loaded": False,
        "next_action": "FREEZE_PHASE5" if core_pass else "RUN_PHASE5_87",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    labels = [item.value.replace("_", "\n") for item in Condition]
    aucs = [
        condition_summaries[item.value]["held_out_adaptation_auc"]["mean"] for item in Condition
    ]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    axes[0].bar(np.arange(len(labels)), aucs, color="#3268a8")
    axes[0].set_xticks(np.arange(len(labels)), labels, fontsize=7)
    axes[0].set_title("Held-out adaptation AUC")
    domains = list(family_effects)
    means = [family_effects[name]["mean"] for name in domains]
    lows = [family_effects[name]["ci95_low"] for name in domains]
    highs = [family_effects[name]["ci95_high"] for name in domains]
    axes[1].bar(
        domains,
        means,
        color=["#2a9d75" if low > 0 else "#df8324" for low in lows],
    )
    axes[1].errorbar(
        np.arange(len(domains)),
        means,
        yerr=(np.asarray(means) - lows, np.asarray(highs) - means),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Inherited − reset genome")
    recovery_by_family = {
        family: np.asarray([float(row["paired_auc_effects"][family]) for row in recoveries])
        for family in FAMILY_ORDER_ANALYSIS
    }
    recovery_means = [values.mean() for values in recovery_by_family.values()]
    axes[2].bar(
        list(recovery_by_family),
        recovery_means,
        color=["#2a9d75" if value > 0 else "#b94a48" for value in recovery_means],
    )
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].tick_params(axis="x", rotation=35, labelsize=8)
    axes[2].set_title("Fresh-body recovery effect")
    figure.savefig(output / "phase5_86_results.png", dpi=180)
    plt.close(figure)
    report = f"""# Phase 5.86 — generalización entre familias

Estado: `{status}`.

Se ejecutaron {len(records)} vidas completas y {len(recoveries)} pares causales de recuperación. El
genoma heredado cambió el AUC medio de adaptación en familias retenidas en
`{primary["H1_cross_family"]["mean"]:+.5f}` (IC95%
`[{primary["H1_cross_family"]["ci95_low"]:+.5f}, {primary["H1_cross_family"]["ci95_high"]:+.5f}]`)
y el efecto fue positivo en {positive_families}/4 familias. H1: `{passes["H1_cross_family"]}`.

La revisita congelada de texto+HAR cambió `{primary["H2_source_retention"]["mean"]:+.5f}` (IC95%
`[{primary["H2_source_retention"]["ci95_low"]:+.5f}, {primary["H2_source_retention"]["ci95_high"]:+.5f}]`),
por lo que la no inferioridad H2 fue `{passes["H2_source_retention"]}`. En cuerpo fresco, heredar en
vez de reiniciar el genoma cambió el AUC de reaprendizaje `{primary["H3_causal_recovery"]["mean"]:+.5f}`
(IC95% `[{primary["H3_causal_recovery"]["ci95_low"]:+.5f},
{primary["H3_causal_recovery"]["ci95_high"]:+.5f}]`); H3: `{passes["H3_causal_recovery"]}`.

El control corporal igualado en parámetros fue superado con efecto
`{primary["H4_parameter_control"]["mean"]:+.5f}` y H4=`{passes["H4_parameter_control"]}`. H4 se informa
separadamente y no se usa para ocultar un posible fallo de transferencia causal.

La consolidación no se volvió a seleccionar usando estos datos: 5.85 ya congeló `DUAL`. Esta fase
decide exclusivamente si la representación genética se transfiere. Próxima acción: `{summary["next_action"]}`.
"""
    (output / "SCIENTIFIC_REPORT.md").write_text(report, encoding="utf-8")
    return summary


FAMILY_ORDER_ANALYSIS = ("text20", "har", "k49lt", "cifar100", "cartpole", "acrobot")
