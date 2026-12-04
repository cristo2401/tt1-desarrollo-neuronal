"""Generate the frozen Phase 5-SOL.1 synthesis payload and overview figure.

This script is deliberately read-only with respect to campaign artifacts.  It only
writes into artifacts/final_report, which is excluded from the frozen source tree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "phase5_sol_1" / "artifacts"
OUT = ARTIFACTS / "final_report"


def load(relative: str) -> dict[str, Any]:
    return json.loads((ARTIFACTS / relative).read_text(encoding="utf-8"))


def capability_contrast(
    analysis: dict[str, Any],
    left_condition: str,
    left_controller: str,
    right_condition: str,
    right_controller: str,
) -> dict[str, Any]:
    left = {"condition": left_condition, "controller": left_controller}
    right = {"condition": right_condition, "controller": right_controller}
    for contrast in analysis["paired_contrasts"]:
        if contrast["left"] == left and contrast["right"] == right:
            return contrast
    raise KeyError(f"missing capability contrast: {left} - {right}")


def ci(metric: dict[str, Any], key: str = "bootstrap_mean_ci95") -> list[float]:
    interval = metric[key]
    return [float(interval["lower"]), float(interval["upper"])]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    resource = load("resource_capability_replication_v1/analysis.json")
    memory = load("memory_replication_v1/analysis.json")
    evolution = load("evolution_replication_v1/analysis.json")
    capability = load("capability_discovery_v1/analysis.json")
    ecology = load("ecology_lifetimes_replication_v1/analysis.json")
    rl = load("rl_ecology_replication_v1/analysis/summary.json")

    cap_inheritance = capability_contrast(
        capability,
        "FULL_INHERITED",
        "ALL_ACTIVE",
        "FULL_RESET",
        "ALL_ACTIVE",
    )

    resource_conditions = [
        "NO_PRIMITIVES_RESOURCE_SHAM",
        "STATIC_PARAMETER_MATCHED",
        "STATIC_TRAIN_MAC_MATCHED",
        "TARGET",
    ]
    resource_labels = ["Sham sin\nprimitivas", "Estática\nparams", "Estática\nMAC", "Primitiva\natención"]
    resource_values = [
        resource["condition_summaries"][name]["final_accuracy"]["mean"]
        for name in resource_conditions
    ]

    memory_conditions = ["NO_MEMORY", "STATELESS", "SHUFFLED_STATE", "EPISODIC"]
    memory_labels = ["Sin memoria", "Stateless", "Estado\nbarajado", "Episódica"]
    memory_acquisition = [
        memory["condition_summaries"][name]["acquisition_auc"]["mean"]
        for name in memory_conditions
    ]
    memory_frozen = [
        memory["condition_summaries"][name]["frozen_accuracy"]["mean"]
        for name in memory_conditions
    ]

    capabilities = capability["design"]["capabilities"]
    capability_labels = [
        "Residual",
        "Memoria",
        "Binding",
        "Conv1D",
        "Conv2D",
        "Routing",
        "Escala",
        "Copia",
    ]
    capability_recovery = [
        cap_inheritance["metrics"][f"capability.{name}.recovery_auc"]["mean_difference"]
        for name in capabilities
    ]

    ecology_order = [
        "BANDIT_FULL_MINUS_BANDIT_RESET",
        "CQL_FULL_MINUS_CQL_RESET",
        "FIXED_FULL_MINUS_FIXED_RESET",
        "PPO_FULL_MINUS_PPO_RESET",
        "PPO_FULL_MINUS_FIXED_FULL",
        "PPO_FULL_MINUS_NOOP_RESET",
        "PPO_FULL_MINUS_PPO_CONTROLLER_ONLY",
        "PPO_FULL_MINUS_PPO_GENOME_ONLY",
    ]
    ecology_labels = [
        "Bandit F-R",
        "CQL F-R",
        "Fijo F-R",
        "PPO F-R",
        "PPO-Fijo F",
        "PPO F-NOOP R",
        "PPO F-ctrl",
        "PPO F-genoma",
    ]
    ecology_recovery = [
        ecology["paired_contrasts"][name]["metrics"]["fresh_body_recovery_delta"]
        for name in ecology_order
    ]

    evolution_metrics = [
        "mean_adaptation_auc_delta",
        "mean_retention_delta",
        "frozen_macro_score",
        "recovery_advantage",
    ]
    evolution_labels = ["Adaptación", "Retención", "Frozen", "Recovery"]
    evolution_sham = evolution["paired_evolved_minus_controls"]["NO_MUTATION_SHAM"]["metrics"]

    rl_order = [
        "ALL_COMPATIBLE_MINUS_NO_PRIMITIVES__FULL",
        "FIXED_REGULATORY_DNA_MINUS_NO_PRIMITIVES__FULL",
        "PPO_STRUCTURAL_MINUS_NO_PRIMITIVES__FULL",
        "PPO_STRUCTURAL__FULL_MINUS_RESET",
    ]
    rl_labels = ["Todo-NOOP F", "ADN fijo-NOOP F", "PPO-NOOP F", "PPO F-R"]
    rl_eval = [rl["paired_contrasts"][name]["evaluation_mean_segment_return"] for name in rl_order]

    summary: dict[str, Any] = {
        "schema": "phase5-sol1-final-synthesis-v1",
        "phase": "5-SOL.1",
        "status": "RETROSPECTIVE_DISCOVERY_COMPLETE_NOT_CONFIRMATORY",
        "campaign_completeness": {
            "resource": {"observed": 24, "expected": 24},
            "memory": {"observed": 48, "expected": 48},
            "rl": {"observed": 64, "expected": 64},
            "evolution": {"observed": 40, "expected": 40},
            "capability": {"observed": 216, "expected": 216},
            "ecology": {"observed": 120, "expected": 120},
            "total_cells": 512,
        },
        "source_payload_hashes": {
            "resource": resource["analysis_payload_sha256"],
            "memory": memory["analysis_payload_sha256"],
            "rl": rl["analysis_sha256"],
            "evolution": evolution["analysis_payload_sha256"],
            "capability": capability["analysis_payload_sha256"],
            "ecology": ecology["analysis_payload_sha256"],
        },
        "resource_capability": {
            "scope": "DISTANT_BINDING_MATCHED_DISCOVERY_ONLY",
            "final_accuracy": dict(zip(resource_conditions, resource_values, strict=True)),
            "target_minus_controls": {
                name: {
                    "estimate": resource["paired_contrasts"][name]["final_accuracy"]["mean"],
                    "ci95": ci(resource["paired_contrasts"][name]["final_accuracy"]),
                }
                for name in resource["paired_contrasts"]
            },
        },
        "episodic_memory": {
            "episodic_acquisition_auc": memory["condition_summaries"]["EPISODIC"]["acquisition_auc"]["mean"],
            "episodic_frozen_accuracy": memory["condition_summaries"]["EPISODIC"]["frozen_accuracy"]["mean"],
            "episodic_inherited_recovery_auc": memory["condition_summaries"]["EPISODIC"]["recovery.inherited_auc"]["mean"],
            "episodic_reset_recovery_auc": memory["condition_summaries"]["EPISODIC"]["recovery.reset_auc"]["mean"],
            "inherited_minus_reset_recovery_auc": {
                "estimate": memory["inheritance_contrast"]["summary"]["mean"],
                "ci95": [
                    memory["inheritance_contrast"]["summary"]["ci95_low"],
                    memory["inheritance_contrast"]["summary"]["ci95_high"],
                ],
                "positive_seeds": "12/12",
            },
        },
        "capability_pilot": {
            "statistical_unit": "ONE_DONOR_WITH_SIX_CHILD_SEEDS_UNDERPOWERED",
            "full_inherited_minus_reset_all_active": {
                "recovery_auc": cap_inheritance["metrics"]["recovery_auc"]["mean_difference"],
                "recovery_endpoint": cap_inheritance["metrics"]["recovery_endpoint"]["mean_difference"],
                "by_capability_recovery_auc": dict(
                    zip(capabilities, capability_recovery, strict=True)
                ),
            },
        },
        "ecology": {
            "observed_range": {
                "acquisition_delta": [0.099096, 0.100506],
                "final_internal_score": [0.287927, 0.289337],
                "final_retention_score": [0.288252, 0.290531],
                "fresh_body_recovery_delta": [0.089242, 0.090843],
            },
            "ppo_full_minus_reset_recovery": {
                "estimate": ecology["paired_contrasts"]["PPO_FULL_MINUS_PPO_RESET"]["metrics"]["fresh_body_recovery_delta"]["estimate"],
                "ci95": [
                    ecology["paired_contrasts"]["PPO_FULL_MINUS_PPO_RESET"]["metrics"]["fresh_body_recovery_delta"]["ci95_low"],
                    ecology["paired_contrasts"]["PPO_FULL_MINUS_PPO_RESET"]["metrics"]["fresh_body_recovery_delta"]["ci95_high"],
                ],
            },
            "interpretation": "MECHANICAL_TRANSPORT_WITHOUT_STABLE_OUTCOME_ADVANTAGE",
        },
        "evolution": {
            "dna_changed": "8/8",
            "unique_final_dna": 8,
            "mean_commits": evolution["condition_summaries"]["EVOLVED"]["metrics"]["commits"]["mean"],
            "versus_no_mutation_sham": {
                metric: {
                    "estimate": evolution_sham[metric]["mean_delta"],
                    "ci95": [
                        evolution_sham[metric]["bootstrap_mean_ci_95"]["lower"],
                        evolution_sham[metric]["bootstrap_mean_ci_95"]["upper"],
                    ],
                }
                for metric in evolution_metrics
            },
            "active_parameter_delta_vs_sham": evolution_sham["mean_active_parameter_delta"]["mean_delta"],
            "training_mac_proxy_delta_vs_sham": evolution_sham["mean_training_mac_delta_proxy"]["mean_delta"],
        },
        "rl": {
            "ppo_full_minus_no_primitives_full": {
                "online_return": rl["paired_contrasts"]["PPO_STRUCTURAL_MINUS_NO_PRIMITIVES__FULL"]["online_mean_segment_return"]["estimate"],
                "frozen_evaluation_return": rl["paired_contrasts"]["PPO_STRUCTURAL_MINUS_NO_PRIMITIVES__FULL"]["evaluation_mean_segment_return"]["estimate"],
                "frozen_ci95": [
                    rl["paired_contrasts"]["PPO_STRUCTURAL_MINUS_NO_PRIMITIVES__FULL"]["evaluation_mean_segment_return"]["ci95"]["lower"],
                    rl["paired_contrasts"]["PPO_STRUCTURAL_MINUS_NO_PRIMITIVES__FULL"]["evaluation_mean_segment_return"]["ci95"]["upper"],
                ],
            },
            "ppo_out_of_support_train_decisions": "186/192 (96.875%)",
            "interpretation": "STRUCTURAL_EDITING_WORKS_MECHANICALLY_BUT_NO_FROZEN_SUPERIORITY",
        },
        "overall_conclusion": {
            "supported": [
                "typed primitive ABI and safe implantation are functional",
                "global attention solves the matched distant-binding mechanism",
                "bounded episodic memory preserves and accelerates context-query recall",
                "lineage, mutation, rollback, and learned structural actions execute reproducibly",
            ],
            "not_supported": [
                "general superiority over non-primitive Phase 5 baselines",
                "stable PPO/CQL advantage across six families",
                "beneficial evolution of DNA on frozen or recovery endpoints",
                "equal-compute claims outside the dedicated resource experiment",
            ],
        },
        "claim_flags": {
            "confirmatory": False,
            "causal_general": False,
            "general_superiority": False,
            "external_test_accessed": False,
        },
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {
        "navy": "#17324D",
        "blue": "#2878B5",
        "cyan": "#45A7C4",
        "green": "#2A9D68",
        "amber": "#E6A23C",
        "red": "#D95D5D",
        "gray": "#93A1AD",
    }
    fig, axes = plt.subplots(3, 2, figsize=(15, 16), constrained_layout=True)
    fig.suptitle(
        "Phase 5-SOL.1 — síntesis experimental",
        fontsize=20,
        fontweight="bold",
        color=colors["navy"],
    )

    ax = axes[0, 0]
    bars = ax.bar(
        resource_labels,
        resource_values,
        color=[colors["gray"], colors["amber"], colors["amber"], colors["green"]],
    )
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("Accuracy final")
    ax.set_title("A. Atención: mecanismo distante-binding")
    for bar, value in zip(bars, resource_values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center")
    ax.text(
        0.02,
        0.02,
        "n=6 · controles por parámetros y MAC",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax = axes[0, 1]
    x = np.arange(len(memory_conditions))
    width = 0.36
    ax.bar(x - width / 2, memory_acquisition, width, label="AUC adquisición", color=colors["blue"])
    ax.bar(x + width / 2, memory_frozen, width, label="Accuracy frozen", color=colors["green"])
    ax.set_xticks(x, memory_labels)
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("B. Memoria episódica acotada")
    ax.legend(frameon=False, loc="upper left")
    ax.text(
        0.02,
        0.02,
        "Recovery heredado−reset: +0.1517 [0.0968, 0.2090] · 12/12",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax = axes[1, 0]
    bar_colors = [colors["green"] if value > 0 else colors["red"] for value in capability_recovery]
    ax.barh(capability_labels, capability_recovery, color=bar_colors)
    ax.axvline(0, color=colors["navy"], linewidth=1)
    ax.set_xlabel("Δ AUC recovery: FULL heredado − reset")
    ax.set_title("C. Herencia por capacidad (ALL_ACTIVE)")
    ax.text(
        0.98,
        0.03,
        "1 donante: exploratorio/underpowered",
        transform=ax.transAxes,
        ha="right",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax = axes[1, 1]
    eco_est = np.array([item["estimate"] for item in ecology_recovery]) * 1000
    eco_low = np.array([item["ci95_low"] for item in ecology_recovery]) * 1000
    eco_high = np.array([item["ci95_high"] for item in ecology_recovery]) * 1000
    y = np.arange(len(ecology_labels))
    ax.errorbar(
        eco_est,
        y,
        xerr=np.vstack([eco_est - eco_low, eco_high - eco_est]),
        fmt="o",
        color=colors["blue"],
        ecolor=colors["gray"],
        capsize=3,
    )
    ax.axvline(0, color=colors["navy"], linewidth=1)
    ax.set_yticks(y, ecology_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Δ recovery × 10³")
    ax.set_title("D. Ecología de seis familias")

    ax = axes[2, 0]
    evo_est = np.array([evolution_sham[name]["mean_delta"] for name in evolution_metrics]) * 100000
    evo_low = np.array(
        [evolution_sham[name]["bootstrap_mean_ci_95"]["lower"] for name in evolution_metrics]
    ) * 100000
    evo_high = np.array(
        [evolution_sham[name]["bootstrap_mean_ci_95"]["upper"] for name in evolution_metrics]
    ) * 100000
    y = np.arange(len(evolution_labels))
    ax.errorbar(
        evo_est,
        y,
        xerr=np.vstack([evo_est - evo_low, evo_high - evo_est]),
        fmt="o",
        color=colors["amber"],
        ecolor=colors["gray"],
        capsize=4,
    )
    ax.axvline(0, color=colors["navy"], linewidth=1)
    ax.set_yticks(y, evolution_labels)
    ax.invert_yaxis()
    ax.set_xlabel("EVOLVED − sham × 10⁵")
    ax.set_title("E. Evolución del ADN: outcomes funcionales")
    ax.text(
        0.02,
        0.02,
        "8 ADN únicos; −1,726 params activos y −1.33M MAC proxy",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax = axes[2, 1]
    rl_est = np.array([item["estimate"] for item in rl_eval])
    rl_low = np.array([item["ci95"]["lower"] for item in rl_eval])
    rl_high = np.array([item["ci95"]["upper"] for item in rl_eval])
    y = np.arange(len(rl_labels))
    ax.errorbar(
        rl_est,
        y,
        xerr=np.vstack([rl_est - rl_low, rl_high - rl_est]),
        fmt="o",
        color=colors["red"],
        ecolor=colors["gray"],
        capsize=4,
    )
    ax.axvline(0, color=colors["navy"], linewidth=1)
    ax.set_yticks(y, rl_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Δ retorno frozen")
    ax.set_title("F. RL real: CartPole + Acrobot")
    ax.text(
        0.02,
        0.02,
        "PPO: 186/192 decisiones OOD (96.9%)",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_color(colors["navy"])

    fig.savefig(OUT / "overview.png", dpi=220, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
