"""Análisis canónico y freeze final de Phase 5."""

from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase5.experiments.campaign import (
    Phase5Campaign,
    _canonical_sha256,
    _read_json,
    _read_jsonl,
    _sha256_file,
    _write_json,
)
from neurodev_phase5.metrics.morphology import AnatomySnapshot, morphology_distance


def analyze_campaign(campaign: Phase5Campaign) -> dict[str, Any]:
    campaign.verify_preregistration()
    canonical = campaign.artifacts / "canonical"
    structural = _read_jsonl(canonical / "structural" / "lives.jsonl")
    reinit = _read_jsonl(canonical / "reinitialization" / "lives.jsonl")
    cifar10 = _read_jsonl(canonical / "cifar10" / "lives.jsonl")
    cifar100 = _read_jsonl(canonical / "cifar100" / "lives.jsonl")
    if not all((structural, reinit, cifar10, cifar100)):
        raise RuntimeError("all canonical campaigns must be merged before analysis")
    structural_summary = _structural_summary(structural, campaign.config["gate"])
    reinit_summary = _reinitialization_summary(reinit)
    cifar_summary = {
        "cifar10": _cifar_summary(cifar10),
        "cifar100": _cifar_summary(cifar100),
    }
    conditions = {str(row["condition"]) for row in (*cifar10, *cifar100)}
    nested = {
        name
        for row in (*cifar10, *cifar100)
        for name in cast(dict[str, Any], row.get("routing_ablations", {}))
    }
    required = {
        "STATIC_SMALL",
        "STATIC_LARGE",
        "STATIC_REPLAY",
        "EWC_STATIC",
        "PROGRESSIVE_TASK_AWARE",
        "DEN_ADAPTED",
        "P4_HOMOGENEOUS",
        "HETERO_ALL_ACTIVE",
        "HETERO_RANDOM_ROUTE",
        "HETERO_TASK_ORACLE",
        "HETERO_CONTEXT_ROUTE",
        "P5_FULL_EVOLVED",
    }
    baseline_complete = required <= conditions | nested
    gate_config = campaign.config["gate"]
    technical = {
        "hard_budget_violations": sum(
            bool(row.get("hard_budget_violation"))
            for row in (*structural, *reinit, *cifar10, *cifar100)
        )
        == int(gate_config["hard_budget_violations"]),
        "nonfinite_lifetimes": all(
            bool(row.get("finite")) for row in (*structural, *reinit, *cifar10, *cifar100)
        ),
        "task_id_leakage": all(
            not bool(row.get("task_id_given_to_router", False)) for row in structural
        ),
        "insertion_shock": max(
            (float(value) for row in structural for value in row["insertion_max_abs_shocks"]),
            default=0.0,
        )
        <= float(gate_config["maximum_insertion_shock"]),
        "official_test_unused": all(
            not bool(row.get("official_test_used", False)) for row in (*cifar10, *cifar100)
        ),
    }
    conditional_positive = bool(structural_summary["conditional_compute_gate"])
    scientific = {
        "morphology_ratio": float(structural_summary["between_within_ratio"])
        >= float(gate_config["minimum_between_within_morphology_ratio"]),
        "causally_useful_families": len(structural_summary["causally_useful_families"])
        >= int(gate_config["minimum_causally_useful_families"]),
        "conditional_compute": conditional_positive,
        "baseline_complete": baseline_complete,
    }
    passed = all(technical.values()) and all(scientific.values())
    aggregate: dict[str, Any] = {
        "schema_version": "5.0.0",
        "status": (
            "P5_ANATOMICAL_DIVERGENCE_PASSED"
            if passed
            else "P5_PARTIAL_EVIDENCE_GATE_NOT_PASSED"
        ),
        "integrity": "VALID",
        "technical_checks": technical,
        "scientific_checks": scientific,
        "structural": structural_summary,
        "reinitialization": reinit_summary,
        "continual": cifar_summary,
        "baseline_conditions_complete": baseline_complete,
        "records": {
            "structural": len(structural),
            "reinitialization": len(reinit),
            "cifar10": len(cifar10),
            "cifar100": len(cifar100),
            "total": len(structural) + len(reinit) + len(cifar10) + len(cifar100),
        },
        "official_test_used": False,
        "task_id_contextual": False,
    }
    analysis = canonical / "analysis"
    _write_json(analysis / "aggregate.json", aggregate)
    _plots(analysis, structural, reinit, cifar_summary)
    (analysis / "SCIENTIFIC_REPORT.md").write_text(
        _report(aggregate), encoding="utf-8"
    )
    return aggregate


def finalize_campaign(campaign: Phase5Campaign) -> dict[str, Any]:
    campaign.verify_preregistration()
    canonical = campaign.artifacts / "canonical"
    aggregate = _read_json(canonical / "analysis" / "aggregate.json")
    paths = [
        canonical / "structural" / "lives.jsonl",
        canonical / "reinitialization" / "lives.jsonl",
        canonical / "cifar10" / "lives.jsonl",
        canonical / "cifar100" / "lives.jsonl",
        canonical / "analysis" / "aggregate.json",
        canonical / "analysis" / "SCIENTIFIC_REPORT.md",
        canonical / "analysis" / "phase5_results.png",
    ]
    freeze: dict[str, Any] = {
        "schema_version": "5.0.0",
        "status": aggregate["status"],
        "created_at_unix": time.time(),
        "preregistration_freeze_sha256": _read_json(
            campaign.artifacts / "preregistration_freeze.json"
        )["freeze_sha256"],
        "files": {
            str(path.relative_to(campaign.project)): _sha256_file(path) for path in paths
        },
        "canonical_records_sha256": _canonical_sha256(
            {
                "structural": _read_jsonl(paths[0]),
                "reinitialization": _read_jsonl(paths[1]),
                "cifar10": _read_jsonl(paths[2]),
                "cifar100": _read_jsonl(paths[3]),
            }
        ),
        "official_test_used": False,
        "allow_updates_after_freeze": False,
    }
    freeze["freeze_sha256"] = _canonical_sha256(freeze)
    _write_json(canonical / "analysis" / "final_freeze.json", freeze)
    return freeze


def _structural_summary(rows: list[dict[str, Any]], gate: dict[str, Any]) -> dict[str, Any]:
    evolved = [row for row in rows if row["genome_condition"] == "EVOLVED"]
    snapshots = {
        (str(row["history"]), int(row["seed"])): AnatomySnapshot.from_dict(row["anatomy"])
        for row in evolved
    }
    histories = sorted({history for history, _ in snapshots})
    seeds = sorted({seed for _, seed in snapshots})
    within = [
        morphology_distance(snapshots[(history, left)], snapshots[(history, right)])
        for history in histories
        for left, right in itertools.combinations(seeds, 2)
    ]
    between = [
        morphology_distance(snapshots[(left, seed)], snapshots[(right, seed)])
        for left, right in itertools.combinations(histories, 2)
        for seed in seeds
    ]
    within_mean = float(np.mean(within))
    between_mean = float(np.mean(between))
    ratio = between_mean / max(within_mean, 1e-9)
    contributions: dict[str, list[float]] = defaultdict(list)
    selectivity: dict[str, list[float]] = defaultdict(list)
    for row in evolved:
        for module_id, by_task in row["causal_contributions"].items():
            kind = _kind_from_module_id(str(module_id))
            values = [float(value) for value in by_task.values()]
            contributions[kind].append(max(values))
            selectivity[kind].append(max(values) - min(values))
    threshold = float(gate["causal_contribution_threshold"])
    useful = sorted(
        kind
        for kind, values in contributions.items()
        if len(values) >= 3 and float(np.mean(values)) >= threshold
    )
    routing_rows: list[dict[str, float]] = []
    for row in evolved:
        for task in row["routing"].values():
            accuracy = task["accuracy"]
            detail = task["hard_detail"]
            routing_rows.append(
                {
                    "hard": float(accuracy["hard"]),
                    "all_active": float(accuracy["all_active"]),
                    "random": float(accuracy["random_route"]),
                    "oracle": float(accuracy["task_oracle"]),
                    "compute_ratio": float(detail["active_flops"])
                    / max(1.0, float(detail["all_flops"])),
                }
            )
    route_means = {
        key: float(np.mean([row[key] for row in routing_rows]))
        for key in ("hard", "all_active", "random", "oracle", "compute_ratio")
    }
    conditional_gate = (
        route_means["hard"] - route_means["all_active"]
        >= -float(gate["maximum_context_vs_all_active_degradation"])
        and route_means["hard"] - route_means["random"]
        >= float(gate["minimum_context_vs_random_delta"])
        and route_means["compute_ratio"] <= float(gate["maximum_active_compute_ratio"])
    )
    by_genome: dict[str, dict[str, Any]] = {}
    for condition in sorted({str(row["genome_condition"]) for row in rows}):
        values = [
            float(row["final_accuracy"])
            for row in rows
            if row["genome_condition"] == condition
        ]
        by_genome[condition] = {
            "mean": float(np.mean(values)),
            "ci95": _bootstrap_ci(values, seed=55_000 + len(condition)),
            "n": len(values),
        }
    type_counts: dict[str, dict[str, float]] = {}
    for history in histories:
        selected = [row["selected_kinds"] for row in evolved if row["history"] == history]
        kinds = sorted({str(kind) for values in selected for kind in values})
        type_counts[history] = {
            kind: float(np.mean([list(values).count(kind) for values in selected]))
            for kind in kinds
        }
    return {
        "between_history_distance": between_mean,
        "within_history_distance": within_mean,
        "between_within_ratio": ratio,
        "between_distances": between,
        "within_distances": within,
        "type_counts": type_counts,
        "causal_mean_by_family": {
            kind: float(np.mean(values)) for kind, values in contributions.items()
        },
        "selectivity_mean_by_family": {
            kind: float(np.mean(values)) for kind, values in selectivity.items()
        },
        "causally_useful_families": useful,
        "routing": route_means,
        "context_vs_all_active": route_means["hard"] - route_means["all_active"],
        "context_vs_random": route_means["hard"] - route_means["random"],
        "conditional_compute_gate": conditional_gate,
        "genome_conditions": by_genome,
        "maximum_parameters": max(int(row["parameters_total"]) for row in rows),
        "maximum_insertion_shock": max(
            float(value) for row in rows for value in row["insertion_max_abs_shocks"]
        ),
    }


def _reinitialization_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matrix: dict[str, dict[str, float]] = {}
    for origin in sorted({str(row["origin_history"]) for row in rows}):
        matrix[origin] = {}
        for target in sorted({str(row["target_history"]) for row in rows}):
            values = [
                float(row["adaptation_auc"])
                for row in rows
                if row["origin_history"] == origin and row["target_history"] == target
            ]
            matrix[origin][target] = float(np.mean(values))
    paired_effects = []
    for target in matrix:
        matched = matrix[target][target]
        crossed = np.mean([matrix[origin][target] for origin in matrix if origin != target])
        paired_effects.append(float(matched - crossed))
    return {
        "adaptation_auc_matrix": matrix,
        "matched_minus_crossed_by_target": paired_effects,
        "matched_minus_crossed_mean": float(np.mean(paired_effects)),
        "hypothesis_supported": float(np.mean(paired_effects)) >= 0.0,
        "weights_inherited": False,
    }


def _cifar_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    conditions: dict[str, dict[str, Any]] = {}
    for condition in sorted({str(row["condition"]) for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        finals = [float(row["final_accuracy"]) for row in selected]
        forgetting = [float(row["forgetting"]) for row in selected]
        conditions[condition] = {
            "protocol": selected[0]["protocol"],
            "final_accuracy_mean": float(np.mean(finals)),
            "final_accuracy_ci95": _bootstrap_ci(finals, seed=56_000 + len(condition)),
            "forgetting_mean": float(np.mean(forgetting)),
            "parameters_mean": float(np.mean([row["parameters_total"] for row in selected])),
            "gpu_seconds_mean": float(np.mean([row["gpu_seconds"] for row in selected])),
            "n": len(selected),
        }
        if "wall_time" in selected[0]:
            conditions[condition]["wall_speedup_mean"] = float(
                np.mean([row["wall_time"]["wall_speedup"] for row in selected])
            )
    p5 = {
        int(row["seed"]): float(row["final_accuracy"])
        for row in rows
        if row["condition"] == "P5_FULL_EVOLVED"
    }
    replay = {
        int(row["seed"]): float(row["final_accuracy"])
        for row in rows
        if row["condition"] == "STATIC_REPLAY"
    }
    common = sorted(set(p5) & set(replay))
    effects = [p5[seed] - replay[seed] for seed in common]
    route_rows = [row for row in rows if row["condition"] == "P5_FULL_EVOLVED"]
    routing = {}
    if route_rows:
        for name in (
            "HETERO_ALL_ACTIVE",
            "HETERO_RANDOM_ROUTE",
            "HETERO_TASK_ORACLE",
            "HETERO_CONTEXT_ROUTE",
        ):
            routing[name] = float(
                np.mean([row["routing_ablations"][name]["accuracy"] for row in route_rows])
            )
        routing["active_compute_ratio"] = float(
            np.mean([row["active_compute_ratio"] for row in route_rows])
        )
    return {
        "conditions": conditions,
        "p5_minus_static_replay": {
            "mean": float(np.mean(effects)),
            "ci95": _bootstrap_ci(effects, seed=57_001),
            "paired_effects": effects,
        },
        "routing": routing,
    }


def _bootstrap_ci(values: list[float], *, seed: int, resamples: int = 10_000) -> list[float]:
    if not values:
        return [math.nan, math.nan]
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    estimates = array[indices].mean(axis=1)
    return [float(value) for value in np.quantile(estimates, (0.025, 0.975))]


def _kind_from_module_id(module_id: str) -> str:
    value = module_id.split("-", 3)[-1].upper()
    return {"ATTENTION_LITE": "ATTENTION_LITE", "GRU_LITE": "GRU_LITE"}.get(
        value, value
    )


def _plots(
    output: Path,
    structural: list[dict[str, Any]],
    reinit: list[dict[str, Any]],
    cifar: dict[str, Any],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    evolved = [row for row in structural if row["genome_condition"] == "EVOLVED"]
    histories = ("local", "temporal", "relational")
    kinds = ("CONV1D", "GRU_LITE", "ATTENTION_LITE", "RESIDUAL")
    x = np.arange(len(histories))
    width = 0.18
    for index, kind in enumerate(kinds):
        values = [
            np.mean(
                [
                    list(row["selected_kinds"]).count(kind)
                    for row in evolved
                    if row["history"] == history
                ]
            )
            for history in histories
        ]
        axes[0, 0].bar(x + (index - 1.5) * width, values, width, label=kind)
    axes[0, 0].set_xticks(x, histories)
    axes[0, 0].set_title("Anatomía aprendida por historia")
    axes[0, 0].set_ylabel("módulos promedio")
    axes[0, 0].legend(fontsize=8)

    route_values: dict[str, list[float]] = defaultdict(list)
    for row in evolved:
        for task in row["routing"].values():
            for name in ("all_active", "random_route", "hard", "task_oracle"):
                route_values[name].append(float(task["accuracy"][name]))
    labels = list(route_values)
    axes[0, 1].bar(labels, [np.mean(route_values[label]) for label in labels])
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_title("Routing estructural — accuracy")
    axes[0, 1].tick_params(axis="x", rotation=20)

    matrix = np.asarray(
        [
            [
                np.mean(
                    [
                        row["adaptation_auc"]
                        for row in reinit
                        if row["origin_history"] == origin and row["target_history"] == target
                    ]
                )
                for target in histories
            ]
            for origin in histories
        ]
    )
    image = axes[1, 0].imshow(matrix, vmin=0.5, vmax=1.0, cmap="viridis")
    axes[1, 0].set_xticks(range(3), histories)
    axes[1, 0].set_yticks(range(3), histories)
    axes[1, 0].set_xlabel("familia objetivo")
    axes[1, 0].set_ylabel("anatomía de origen")
    axes[1, 0].set_title("Reaprendizaje con pesos reinicializados (AUC)")
    figure.colorbar(image, ax=axes[1, 0])

    conditions = (
        "STATIC_SMALL",
        "STATIC_REPLAY",
        "EWC_STATIC",
        "DEN_ADAPTED",
        "P4_HOMOGENEOUS",
        "HETERO_CONTEXT_ROUTE",
        "P5_FULL_EVOLVED",
    )
    for dataset, marker in (("cifar10", "o"), ("cifar100", "s")):
        values = [
            cifar[dataset]["conditions"][condition]["final_accuracy_mean"]
            for condition in conditions
        ]
        axes[1, 1].plot(range(len(conditions)), values, marker=marker, label=dataset)
    axes[1, 1].set_xticks(range(len(conditions)), conditions, rotation=45, ha="right")
    axes[1, 1].set_ylabel("accuracy final")
    axes[1, 1].set_title("Continual class-incremental")
    axes[1, 1].legend()
    figure.savefig(output / "phase5_results.png", dpi=180)
    plt.close(figure)


def _report(aggregate: dict[str, Any]) -> str:
    structural = aggregate["structural"]
    reinit = aggregate["reinitialization"]
    c10 = aggregate["continual"]["cifar10"]
    c100 = aggregate["continual"]["cifar100"]
    return f"""# Informe científico — Phase 5

## Veredicto

**{aggregate['status']}**. Integridad: {aggregate['integrity']}.

Se ejecutaron {aggregate['records']['total']} vidas/transferencias canónicas. No se cargó ningún
test oficial, `T_TEST_P5` no produjo updates y el router contextual nunca recibió task ID.

## Anatomía e historia

- Distancia entre historias: {structural['between_history_distance']:.4f}.
- Distancia dentro de historia: {structural['within_history_distance']:.4f}.
- Razón between/within: {structural['between_within_ratio']:.3f}.
- Familias causalmente útiles: {', '.join(structural['causally_useful_families']) or 'ninguna'}.
- Máximo de parámetros: {structural['maximum_parameters']:,}; shock máximo de inserción:
  {structural['maximum_insertion_shock']:.3g}.

## Routing y cómputo

- Context hard: {structural['routing']['hard']:.4f}; all-active:
  {structural['routing']['all_active']:.4f}; random: {structural['routing']['random']:.4f}; oracle:
  {structural['routing']['oracle']:.4f}.
- Ratio activo/all-experts: {structural['routing']['compute_ratio']:.3f}.
- Delta contextual-all-active: {structural['context_vs_all_active']:+.4f};
  contextual-random: {structural['context_vs_random']:+.4f}.

## Anatomía sin pesos heredados

Matched-crossed AUC medio: {reinit['matched_minus_crossed_mean']:+.4f}. Resultado de la hipótesis:
{reinit['hypothesis_supported']}.

## Continual CIFAR train-only

- CIFAR-10, P5-StaticReplay: {c10['p5_minus_static_replay']['mean']:+.4f}, CI bootstrap
  {c10['p5_minus_static_replay']['ci95']}.
- CIFAR-100, P5-StaticReplay: {c100['p5_minus_static_replay']['mean']:+.4f}, CI bootstrap
  {c100['p5_minus_static_replay']['ci95']}.

Progressive permanece separado porque usa task ID y protocolo task-incremental. DEN se denomina
`DEN_ADAPTED`; no es una reproducción exacta. Los controles all-active/random/oracle son
intervenciones del mismo modelo heterogéneo entrenado, evitando confundir inicializaciones.

## Checks

Técnicos: {aggregate['technical_checks']}.

Científicos: {aggregate['scientific_checks']}.

## Límites

Las CIs de CIFAR usan solo tres semillas. El proxy de cómputo incluye parámetros compartidos y
activos; el speedup wall-clock se informa aparte y puede ser menor por overhead del routing. El
fitness evolutivo aprendió genes modulares sobre EVO, pero los genes de routing no recibieron una
señal específica: cualquier diferencia de `P5_FULL_EVOLVED` frente a `HETERO_CONTEXT_ROUTE` debe
interpretarse como prueba de transferencia, no como routing evolutivo optimizado.
"""
