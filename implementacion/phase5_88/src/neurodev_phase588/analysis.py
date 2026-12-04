"""Prueba confirmatoria de órganos genéticos modales."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase588.models import Condition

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


def _effect(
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
        raise RuntimeError("5.88 analysis requires 48 lifetimes and 8 recoveries")
    seeds = tuple(range(8901, 8909))
    by = {(int(row["seed"]), str(row["condition"])): row for row in records}
    rng = np.random.default_rng(58_800_001)
    summaries: dict[str, dict[str, Any]] = {}
    for condition in Condition:
        rows = [by[(seed, condition.value)] for seed in seeds]
        summaries[condition.value] = {
            metric: _bootstrap(np.asarray([float(row["summary"][metric]) for row in rows]), rng)
            for metric in rows[0]["summary"]
        }
    family_effects: dict[str, dict[str, float]] = {}
    for family in TARGETS:
        values = np.asarray(
            [
                next(
                    row["auc"]
                    for row in by[(seed, Condition.MODULAR_SENSORY_STABLE.value)][
                        "pass_1_acquisition"
                    ]
                    if row["family"] == family
                )
                - next(
                    row["auc"]
                    for row in by[(seed, Condition.GENERIC_LINEAR_STABLE.value)][
                        "pass_1_acquisition"
                    ]
                    if row["family"] == family
                )
                for seed in seeds
            ]
        )
        family_effects[family] = _bootstrap(values, rng)
    recovery_family_effects = {
        family: _bootstrap(
            np.asarray([float(row["paired_auc_effects"][family]) for row in recoveries]),
            rng,
        )
        for family in FAMILIES
    }
    positive_targets = sum(value["mean"] > 0 for value in family_effects.values())
    positive_recovery = sum(value["mean"] > 0 for value in recovery_family_effects.values())
    primary = {
        "H1_modal_adaptation": _bootstrap(
            _effect(
                by,
                seeds,
                Condition.MODULAR_SENSORY_STABLE,
                Condition.GENERIC_LINEAR_STABLE,
                "held_out_adaptation_auc",
            ),
            rng,
        ),
        "H2_source_retention": _bootstrap(
            _effect(
                by,
                seeds,
                Condition.MODULAR_SENSORY_STABLE,
                Condition.GENERIC_LINEAR_STABLE,
                "frozen_source_retention",
            ),
            rng,
        ),
        "H3_sensory_recovery": _bootstrap(
            np.asarray([float(row["mean_paired_auc_effect"]) for row in recoveries]), rng
        ),
        "H4_inherited_core": _bootstrap(
            _effect(
                by,
                seeds,
                Condition.MODULAR_SENSORY_STABLE,
                Condition.MODULAR_SENSORY_RESET_CORE,
                "held_out_adaptation_auc",
            ),
            rng,
        ),
        "H5_capacity": _bootstrap(
            _effect(
                by,
                seeds,
                Condition.MODULAR_SENSORY_STABLE,
                Condition.CAPACITY_MATCHED_PHENOTYPE,
                "held_out_adaptation_auc",
            ),
            rng,
        ),
        "H6_compartments": _bootstrap(
            _effect(
                by,
                seeds,
                Condition.MODULAR_SENSORY_COMPARTMENTAL,
                Condition.MODULAR_SENSORY_STABLE,
                "held_out_adaptation_auc",
            ),
            rng,
        ),
    }
    passed = {
        "H1_modal_adaptation": primary["H1_modal_adaptation"]["ci95_low"] > 0
        and positive_targets >= 3,
        "H2_source_retention": primary["H2_source_retention"]["ci95_low"] > -0.02,
        "H3_sensory_recovery": primary["H3_sensory_recovery"]["ci95_low"] > 0
        and positive_recovery >= 4,
        "H4_inherited_core": primary["H4_inherited_core"]["ci95_low"] > 0,
        "H5_capacity": primary["H5_capacity"]["ci95_low"] > 0,
        "H6_compartments": primary["H6_compartments"]["ci95_low"] > 0,
    }
    core_pass = all(
        passed[name]
        for name in (
            "H1_modal_adaptation",
            "H2_source_retention",
            "H3_sensory_recovery",
        )
    )
    status = (
        "P588_CROSS_MODAL_GENETIC_MEMORY_VALIDATED"
        if core_pass
        else "P588_FINAL_CALIBRATION_REQUIRED"
    )
    summary: dict[str, Any] = {
        "schema": "phase5.88-analysis-v1",
        "status": status,
        "lifetimes": len(records),
        "recovery_pairs": len(recoveries),
        "condition_summaries": summaries,
        "target_family_effects_modal_vs_generic": family_effects,
        "recovery_family_effects": recovery_family_effects,
        "positive_target_families": positive_targets,
        "positive_recovery_families": positive_recovery,
        "primary_contrasts": primary,
        "hypotheses_passed": passed,
        "phase5_core_criteria_passed": core_pass,
        "selected_genome": Condition.MODULAR_SENSORY_STABLE.value,
        "compartments_selected": passed["H6_compartments"],
        "all_frozen_inference_weights_unchanged": all(
            row["pass_2_frozen_inference"]["weights_unchanged"] for row in records
        ),
        "official_test_loaded": False,
        "next_action": "FREEZE_PHASE5" if core_pass else "RUN_PHASE5_89_CALIBRATION",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    labels = [item.value.replace("_", "\n") for item in Condition]
    aucs = [summaries[item.value]["held_out_adaptation_auc"]["mean"] for item in Condition]
    figure, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    axes[0].bar(np.arange(len(labels)), aucs, color="#386fa4")
    axes[0].set_xticks(np.arange(len(labels)), labels, fontsize=7)
    axes[0].set_title("Held-out adaptation AUC")
    means = [family_effects[name]["mean"] for name in TARGETS]
    lows = [family_effects[name]["ci95_low"] for name in TARGETS]
    highs = [family_effects[name]["ci95_high"] for name in TARGETS]
    axes[1].bar(TARGETS, means, color=["#2a9d75" if low > 0 else "#df8324" for low in lows])
    axes[1].errorbar(
        np.arange(len(TARGETS)),
        means,
        yerr=(np.asarray(means) - lows, np.asarray(highs) - means),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Modal − generic sensor")
    recovery_means = [recovery_family_effects[name]["mean"] for name in FAMILIES]
    axes[2].bar(
        FAMILIES,
        recovery_means,
        color=["#2a9d75" if value > 0 else "#b94a48" for value in recovery_means],
    )
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].tick_params(axis="x", rotation=35, labelsize=8)
    axes[2].set_title("Inherited − reset sensory organs")
    figure.savefig(output / "phase5_88_results.png", dpi=180)
    plt.close(figure)
    report = f"""# Phase 5.88 — memoria genética modal

Estado: `{status}`.

Los órganos modales cambiaron el AUC retenido frente a sensores lineales en
`{primary["H1_modal_adaptation"]["mean"]:+.5f}` (IC95%
`[{primary["H1_modal_adaptation"]["ci95_low"]:+.5f},
{primary["H1_modal_adaptation"]["ci95_high"]:+.5f}]`) y ayudaron en {positive_targets}/4 familias;
H1=`{passed["H1_modal_adaptation"]}`. La retención de texto+HAR cambió
`{primary["H2_source_retention"]["mean"]:+.5f}`, H2=`{passed["H2_source_retention"]}`.

Con cuerpos y core central emparejados, heredar sólo los órganos sensoriales cambió el AUC
`{primary["H3_sensory_recovery"]["mean"]:+.5f}` (IC95%
`[{primary["H3_sensory_recovery"]["ci95_low"]:+.5f},
{primary["H3_sensory_recovery"]["ci95_high"]:+.5f}]`) y fue positivo en
{positive_recovery}/6 familias; H3=`{passed["H3_sensory_recovery"]}`.

El core histórico H4=`{passed["H4_inherited_core"]}`, el control de capacidad H5=`{passed["H5_capacity"]}`
y la reintroducción de compartimentos H6=`{passed["H6_compartments"]}`. Los compartimentos sólo se
seleccionan si H6 pasa; de otro modo el genoma congelado es `MODULAR_SENSORY_STABLE`.

Próxima acción: `{summary["next_action"]}`.
"""
    (output / "SCIENTIFIC_REPORT.md").write_text(report, encoding="utf-8")
    return summary
