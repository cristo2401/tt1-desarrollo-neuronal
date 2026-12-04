"""Análisis confirmatorio de estabilidad, compartimentos e interfaz canónica."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase587.models import Condition

plt.switch_backend("Agg")

FAMILIES = ("text20", "har", "k49lt", "cifar100", "cartpole", "acrobot")
TARGETS = FAMILIES[2:]


def _bootstrap(values: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    draws = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def _summary_effect(
    by: dict[tuple[int, str], dict[str, Any]],
    seeds: tuple[int, ...],
    first: Condition,
    second: Condition,
    metric: str,
) -> np.ndarray:
    return np.asarray(
        [
            float(by[(seed, first.value)]["summary"][metric])
            - float(by[(seed, second.value)]["summary"][metric])
            for seed in seeds
        ]
    )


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
        raise RuntimeError("5.87 analysis requires 48 lifetimes and 8 recovery pairs")
    seeds = tuple(range(8801, 8809))
    by = {(int(row["seed"]), str(row["condition"])): row for row in records}
    rng = np.random.default_rng(58_700_001)
    condition_summaries: dict[str, dict[str, Any]] = {}
    for condition in Condition:
        rows = [by[(seed, condition.value)] for seed in seeds]
        condition_summaries[condition.value] = {
            metric: _bootstrap(np.asarray([float(row["summary"][metric]) for row in rows]), rng)
            for metric in rows[0]["summary"]
        }
    family_effects: dict[str, dict[str, float]] = {}
    for family in TARGETS:
        effects = np.asarray(
            [
                next(
                    row["auc"]
                    for row in by[(seed, Condition.CANONICAL_COMPARTMENTAL.value)][
                        "pass_1_acquisition"
                    ]
                    if row["family"] == family
                )
                - next(
                    row["auc"]
                    for row in by[(seed, Condition.CANONICAL_STABLE_ONLY.value)][
                        "pass_1_acquisition"
                    ]
                    if row["family"] == family
                )
                for seed in seeds
            ]
        )
        family_effects[family] = _bootstrap(effects, rng)
    primary = {
        "H1_adaptation": _bootstrap(
            _summary_effect(
                by,
                seeds,
                Condition.CANONICAL_COMPARTMENTAL,
                Condition.CANONICAL_STABLE_ONLY,
                "held_out_adaptation_auc",
            ),
            rng,
        ),
        "H2_retention": _bootstrap(
            _summary_effect(
                by,
                seeds,
                Condition.CANONICAL_COMPARTMENTAL,
                Condition.CANONICAL_STABLE_ONLY,
                "frozen_source_retention",
            ),
            rng,
        ),
        "H3_compartment_recovery": _bootstrap(
            np.asarray([float(row["mean_paired_auc_effect"]) for row in recoveries]),
            rng,
        ),
        "H4_stable_inheritance": _bootstrap(
            _summary_effect(
                by,
                seeds,
                Condition.CANONICAL_COMPARTMENTAL,
                Condition.CANONICAL_RESET_COMPARTMENTAL,
                "held_out_adaptation_auc",
            ),
            rng,
        ),
        "H5_capacity": _bootstrap(
            _summary_effect(
                by,
                seeds,
                Condition.CANONICAL_COMPARTMENTAL,
                Condition.CANONICAL_CAPACITY_MATCHED,
                "held_out_adaptation_auc",
            ),
            rng,
        ),
    }
    positive_families = sum(value["mean"] > 0 for value in family_effects.values())
    passed = {
        "H1_adaptation": primary["H1_adaptation"]["ci95_low"] > 0 and positive_families >= 3,
        "H2_retention": primary["H2_retention"]["ci95_low"] > -0.02,
        "H3_compartment_recovery": primary["H3_compartment_recovery"]["ci95_low"] > 0,
        "H4_stable_inheritance": primary["H4_stable_inheritance"]["ci95_low"] > 0,
        "H5_capacity": primary["H5_capacity"]["ci95_low"] > 0,
    }
    core_pass = all(passed[name] for name in passed if name != "H5_capacity")
    status = (
        "P587_STABLE_COMPARTMENTAL_GENERALIZATION_VALIDATED"
        if core_pass
        else "P587_INTERFACE_OR_COMPARTMENT_ITERATION_REQUIRED"
    )
    summary: dict[str, Any] = {
        "schema": "phase5.87-analysis-v1",
        "status": status,
        "lifetimes": len(records),
        "recovery_pairs": len(recoveries),
        "condition_summaries": condition_summaries,
        "target_family_effects_compartmental_vs_stable": family_effects,
        "positive_target_families": positive_families,
        "primary_contrasts": primary,
        "hypotheses_passed": passed,
        "phase5_core_criteria_passed": core_pass,
        "all_frozen_inference_weights_unchanged": all(
            row["pass_2_frozen_inference"]["weights_unchanged"] for row in records
        ),
        "official_test_loaded": False,
        "next_action": "FREEZE_PHASE5" if core_pass else "RUN_TARGETED_ITERATION",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    labels = [item.value.replace("_", "\n") for item in Condition]
    aucs = [
        condition_summaries[item.value]["held_out_adaptation_auc"]["mean"] for item in Condition
    ]
    figure, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    axes[0].bar(np.arange(len(labels)), aucs, color="#386fa4")
    axes[0].set_xticks(np.arange(len(labels)), labels, fontsize=7)
    axes[0].set_title("Held-out adaptation AUC")
    means = [family_effects[name]["mean"] for name in TARGETS]
    lows = [family_effects[name]["ci95_low"] for name in TARGETS]
    highs = [family_effects[name]["ci95_high"] for name in TARGETS]
    axes[1].bar(
        TARGETS,
        means,
        color=["#2a9d75" if low > 0 else "#df8324" for low in lows],
    )
    axes[1].errorbar(
        np.arange(len(TARGETS)),
        means,
        yerr=(np.asarray(means) - lows, np.asarray(highs) - means),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Compartments − stable only")
    recovery_means = [
        np.mean([float(row["paired_auc_effects"][family]) for row in recoveries])
        for family in FAMILIES
    ]
    axes[2].bar(
        FAMILIES,
        recovery_means,
        color=["#2a9d75" if value > 0 else "#b94a48" for value in recovery_means],
    )
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].tick_params(axis="x", rotation=35, labelsize=8)
    axes[2].set_title("Learned − reset compartments")
    figure.savefig(output / "phase5_87_results.png", dpi=180)
    plt.close(figure)
    report = f"""# Phase 5.87 — estabilidad y plasticidad compartimental

Estado: `{status}`.

Los compartimentos cambiaron el AUC retenido frente al sustrato estable en
`{primary["H1_adaptation"]["mean"]:+.5f}` (IC95%
`[{primary["H1_adaptation"]["ci95_low"]:+.5f}, {primary["H1_adaptation"]["ci95_high"]:+.5f}]`) y
fueron positivos en {positive_families}/4 familias; H1=`{passed["H1_adaptation"]}`. La diferencia de
retención de texto+HAR fue `{primary["H2_retention"]["mean"]:+.5f}` (IC95%
`[{primary["H2_retention"]["ci95_low"]:+.5f}, {primary["H2_retention"]["ci95_high"]:+.5f}]`),
H2=`{passed["H2_retention"]}`.

En cuerpo fresco y sustrato estable emparejado, heredar los compartimentos cambió el AUC
`{primary["H3_compartment_recovery"]["mean"]:+.5f}` (IC95%
`[{primary["H3_compartment_recovery"]["ci95_low"]:+.5f},
{primary["H3_compartment_recovery"]["ci95_high"]:+.5f}]`), H3=`{passed["H3_compartment_recovery"]}`.
El sustrato heredado superó al sustrato reiniciado con efecto
`{primary["H4_stable_inheritance"]["mean"]:+.5f}`, H4=`{passed["H4_stable_inheritance"]}`. El control
de capacidad H5 fue `{passed["H5_capacity"]}`.

Próxima acción preregistrada: `{summary["next_action"]}`.
"""
    (output / "SCIENTIFIC_REPORT.md").write_text(report, encoding="utf-8")
    return summary
