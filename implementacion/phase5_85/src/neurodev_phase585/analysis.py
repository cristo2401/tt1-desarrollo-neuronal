"""Selección confirmatoria de consolidación Phase 5.85."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase585.consolidation import ConsolidationKind

plt.switch_backend("Agg")


def _bootstrap(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    draws = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def analyze(root: Path, output: Path) -> dict[str, Any]:
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "lifetimes").glob("*.json"))
    ]
    by = {(int(row["seed"]), str(row["condition"])): row["summary"] for row in records}
    rng = np.random.default_rng(58_500_001)
    summaries: dict[str, dict[str, Any]] = {}
    for condition in ConsolidationKind:
        rows = [values for (seed, name), values in by.items() if name == condition.value]
        summaries[condition.value] = {}
        for metric in rows[0]:
            values = np.asarray([float(row[metric]) for row in rows])
            mean, low, high = _bootstrap(values, rng)
            summaries[condition.value][metric] = {
                "mean": mean,
                "ci95_low": low,
                "ci95_high": high,
            }
    baseline = summaries[ConsolidationKind.DUAL.value]["acquisition"]["mean"]
    contrasts: dict[str, dict[str, float]] = {}
    eligible: list[tuple[float, str]] = []
    for condition in ConsolidationKind:
        if condition is ConsolidationKind.DUAL:
            continue
        acquisition_effects = np.asarray(
            [
                float(by[(seed, condition.value)]["acquisition"])
                - float(by[(seed, ConsolidationKind.DUAL.value)]["acquisition"])
                for seed in range(8601, 8613)
            ]
        )
        retention_effects = np.asarray(
            [
                float(by[(seed, condition.value)]["frozen_retention"])
                - float(by[(seed, ConsolidationKind.DUAL.value)]["frozen_retention"])
                for seed in range(8601, 8613)
            ]
        )
        acq = _bootstrap(acquisition_effects, rng)
        ret = _bootstrap(retention_effects, rng)
        contrasts[condition.value] = {
            "acquisition_effect": acq[0],
            "acquisition_ci95_low": acq[1],
            "acquisition_ci95_high": acq[2],
            "retention_effect": ret[0],
            "retention_ci95_low": ret[1],
            "retention_ci95_high": ret[2],
        }
        candidate_summary = summaries[condition.value]
        if candidate_summary["acquisition"]["mean"] >= baseline - 0.01:
            score = (
                candidate_summary["frozen_retention"]["mean"]
                + 0.25 * candidate_summary["causal_genome_gap"]["mean"]
                - 0.20 * candidate_summary["forgetting"]["mean"]
            )
            eligible.append((float(score), condition.value))
    eligible.sort(reverse=True)
    empirical_winner = eligible[0][1]
    superior = contrasts[empirical_winner]["retention_ci95_low"] > 0
    selected = empirical_winner if superior else ConsolidationKind.DUAL.value
    status = "P585_CONSOLIDATION_SUPERIOR" if superior else "P585_DUAL_SUFFICIENT"
    recovery_records = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "recovery").glob("*.json"))
    }
    recovery_by_seed: dict[tuple[int, str, str], float] = {}
    genome_recovery_by_seed: dict[tuple[int, str, str], float] = {}
    for rows in recovery_records.values():
        first = rows[0]
        key = (
            int(first["seed"]),
            str(first["source_condition"]).removeprefix("P585_"),
            str(first["recovery_condition"]),
        )
        recovery_by_seed[key] = float(np.mean([float(row["accuracy_auc"]) for row in rows]))
        genome_recovery_by_seed[key] = float(
            np.mean([float(row["genome_only_auc"]) for row in rows])
        )
    recovery_summaries: dict[str, dict[str, Any]] = {}
    for condition in ConsolidationKind:
        recovery_summaries[condition.value] = {}
        for recovery_condition in (
            "INHERITED_ALL",
            "INHERITED_BODY_GENOME_RESET",
            "REINITIALIZED_ALL",
            "REINITIALIZED_BODY_INHERITED_GENOME",
        ):
            keys = [
                key
                for key in recovery_by_seed
                if key[1:] == (condition.value, recovery_condition)
            ]
            values = np.asarray([recovery_by_seed[key] for key in sorted(keys)])
            genome_values = np.asarray(
                [genome_recovery_by_seed[key] for key in sorted(keys)]
            )
            auc = _bootstrap(values, rng)
            genome_auc = _bootstrap(genome_values, rng)
            recovery_summaries[condition.value][recovery_condition] = {
                "accuracy_auc": {
                    "mean": auc[0],
                    "ci95_low": auc[1],
                    "ci95_high": auc[2],
                },
                "genome_only_auc": {
                    "mean": genome_auc[0],
                    "ci95_low": genome_auc[1],
                    "ci95_high": genome_auc[2],
                },
            }
    recovery_causal: dict[str, dict[str, float]] = {}
    for condition in ConsolidationKind:
        inherited_effects = np.asarray(
            [
                recovery_by_seed[(seed, condition.value, "INHERITED_ALL")]
                - recovery_by_seed[
                    (seed, condition.value, "INHERITED_BODY_GENOME_RESET")
                ]
                for seed in range(8601, 8613)
            ]
        )
        transfer_effects = np.asarray(
            [
                recovery_by_seed[
                    (seed, condition.value, "REINITIALIZED_BODY_INHERITED_GENOME")
                ]
                - recovery_by_seed[(seed, condition.value, "REINITIALIZED_ALL")]
                for seed in range(8601, 8613)
            ]
        )
        inherited = _bootstrap(inherited_effects, rng)
        transfer = _bootstrap(transfer_effects, rng)
        recovery_causal[condition.value] = {
            "same_body_genome_effect": inherited[0],
            "same_body_ci95_low": inherited[1],
            "same_body_ci95_high": inherited[2],
            "fresh_body_genome_effect": transfer[0],
            "fresh_body_ci95_low": transfer[1],
            "fresh_body_ci95_high": transfer[2],
        }
    summary: dict[str, Any] = {
        "schema": "phase5.85-analysis-v1",
        "status": status,
        "lifetimes": len(records),
        "recovery_files": len(list((root / "recovery").glob("*.json"))),
        "summaries": summaries,
        "recovery_summaries": recovery_summaries,
        "recovery_causal_contrasts": recovery_causal,
        "contrasts_vs_dual": contrasts,
        "empirical_winner": empirical_winner,
        "selected_for_phase5_86": selected,
        "superiority_passed": superior,
        "all_inference_weights_unchanged": all(
            row["inference_weights_unchanged"] for row in records
        ),
        "official_test_loaded": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    labels = [condition.value.replace("_", "\n") for condition in ConsolidationKind]
    retention = [summaries[condition.value]["frozen_retention"]["mean"] for condition in ConsolidationKind]
    acquisition = [summaries[condition.value]["acquisition"]["mean"] for condition in ConsolidationKind]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, acquisition, 0.4, label="Acquisition")
    axes[0].bar(x + 0.2, retention, 0.4, label="Retention")
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set_ylim(0.90, 1.0)
    axes[0].legend()
    axes[0].set_title("Genetic consolidation stress test")
    effects = [0.0] + [contrasts[c.value]["retention_effect"] for c in tuple(ConsolidationKind)[1:]]
    lows = [0.0] + [contrasts[c.value]["retention_ci95_low"] for c in tuple(ConsolidationKind)[1:]]
    highs = [0.0] + [contrasts[c.value]["retention_ci95_high"] for c in tuple(ConsolidationKind)[1:]]
    axes[1].bar(labels, effects, color=["#777777"] + ["#2ca089" if low > 0 else "#d98324" for low in lows[1:]])
    axes[1].errorbar(x, effects, yerr=(np.asarray(effects)-lows, np.asarray(highs)-effects), fmt="none", ecolor="black", capsize=3)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Paired retention effect vs DUAL")
    axes[1].tick_params(axis="x", labelsize=8)
    figure.savefig(output / "phase5_85_results.png", dpi=180)
    plt.close(figure)
    winner_values = summaries[selected]
    winner_recovery = recovery_causal[selected]
    report = f"""# Phase 5.85 — consolidación genética

Estado: `{status}`.

Se ejecutaron {len(records)} continuaciones interferentes y {summary['recovery_files']} archivos de
recuperación. El mejor score empírico fue `{empirical_winner}`; la estrategia congelada para 5.86 es
`{selected}` porque la superioridad preregistrada fue `{superior}`.

La estrategia seleccionada obtuvo adquisición `{winner_values['acquisition']['mean']:.5f}`, retención
`{winner_values['frozen_retention']['mean']:.5f}`, olvido `{winner_values['forgetting']['mean']:.5f}` y
brecha genética causal `{winner_values['causal_genome_gap']['mean']:.5f}`.

En recuperación, heredar el genoma en el mismo cuerpo produjo un efecto AUC pareado de
`{winner_recovery['same_body_genome_effect']:+.5f}` (IC95%
`[{winner_recovery['same_body_ci95_low']:+.5f}, {winner_recovery['same_body_ci95_high']:+.5f}]`).
Al reiniciar el cuerpo, heredar sólo el genoma produjo `{winner_recovery['fresh_body_genome_effect']:+.5f}`
(IC95% `[{winner_recovery['fresh_body_ci95_low']:+.5f},
{winner_recovery['fresh_body_ci95_high']:+.5f}]`) frente a reiniciar todo.

Un resultado `P585_DUAL_SUFFICIENT` no es un fallo del genoma: significa que Fisher, SI, EMA y la
homeostasis ensayada no justifican su complejidad frente a entrenar explícitamente la rama genética.
"""
    (output / "SCIENTIFIC_REPORT.md").write_text(report, encoding="utf-8")
    (output / "selection_freeze.json").write_text(
        json.dumps(
            {
                "schema": "phase5.85-selection-v1",
                "status": status,
                "selected": selected,
                "empirical_winner": empirical_winner,
                "superiority_passed": superior,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
