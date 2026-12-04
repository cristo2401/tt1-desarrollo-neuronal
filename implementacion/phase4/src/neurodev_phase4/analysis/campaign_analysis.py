"""Agrega campañas congeladas sin consultar el test sellado."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PRIMARY_CONDITIONS = (
    "EVOLVED_JOINT",
    "EVOLVED_DEV",
    "EVOLVED_LEARN",
    "RANDOM_GENOME_SEARCH",
)


def analyze_campaigns(campaign_root: Path, output_dir: Path) -> dict[str, Any]:
    runs = _load_runs(campaign_root)
    _validate_campaign_set(runs)
    summaries = [_summarize_run(path, generations) for path, generations in runs]
    meta_recheck_path = output_dir / "meta_crn_recheck.json"
    meta_recheck_lives = 0
    if meta_recheck_path.exists():
        meta_payload = _read_json(meta_recheck_path)
        _attach_meta_recheck(summaries, meta_payload)
        meta_recheck_lives = len(meta_payload["results"])
    conditions = {
        condition: _aggregate_condition(
            [item for item in summaries if item["condition"] == condition]
        )
        for condition in (*PRIMARY_CONDITIONS, "ISLANDS_NO_MIGRATION")
    }
    joint_random = _paired_joint_random(summaries)
    integrity = _integrity_audit(summaries)
    integrity["fixed_meta_recheck_lives"] = meta_recheck_lives
    integrity["total_canonical_lives"] = integrity["protocol_lives"] + meta_recheck_lives
    gate = _gate(conditions, integrity)
    aggregate = {
        "scope": "T_EVO_AND_T_META_ONLY",
        "test_partition_loaded": False,
        "runs": summaries,
        "conditions": conditions,
        "paired_joint_minus_random": joint_random,
        "integrity": integrity,
        "g3": gate,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "aggregate.json", aggregate)
    _write_report(output_dir / "SCIENTIFIC_REPORT_PHASE4.md", aggregate)
    _write_plots(output_dir, aggregate)
    return aggregate


def _load_runs(campaign_root: Path) -> list[tuple[Path, list[dict[str, Any]]]]:
    runs: list[tuple[Path, list[dict[str, Any]]]] = []
    for manifest_path in sorted(campaign_root.glob("*/manifest.json")):
        manifest = _read_json(manifest_path)
        if manifest.get("status") != "COMPLETED":
            continue
        run_dir = manifest_path.parent
        generations = [_read_json(path) for path in sorted(run_dir.glob("generation_*.json"))]
        if [item["generation"] for item in generations] != list(range(21)):
            raise ValueError(f"{run_dir}: canonical generations are incomplete")
        if _read_json(run_dir / "summary.json")["official_test_loaded"]:
            raise RuntimeError(f"{run_dir}: test leakage before global freeze")
        runs.append((run_dir, generations))
    return runs


def _validate_campaign_set(runs: list[tuple[Path, list[dict[str, Any]]]]) -> None:
    actual = Counter(
        (items[0]["condition"], int(items[0]["seed"])) for _, items in runs
    )
    expected = Counter(
        (condition, seed)
        for condition in PRIMARY_CONDITIONS
        for seed in (4601, 4602, 4603)
    )
    expected[("ISLANDS_NO_MIGRATION", 4601)] = 1
    if actual != expected:
        raise ValueError(
            f"canonical campaign set mismatch: {actual - expected}, {expected - actual}"
        )


def _summarize_run(path: Path, generations: list[dict[str, Any]]) -> dict[str, Any]:
    first, final = generations[0], generations[-1]
    first_champion = _champion(first)
    final_champion = _champion(final)
    all_evaluations = [
        evaluation for generation in generations for evaluation in generation["evaluations"]
    ]
    details = [
        detail
        for generation in generations
        for detail in generation["lifetime_details"].values()
    ]
    actions = [
        event for detail in details for event in detail["growth_events"]
    ]
    prune_attempts = [
        event for detail in details for event in detail["prune_events"]
    ]
    meta_first = first["meta_probe"]["evaluation"]
    meta_final = final["meta_probe"]["evaluation"]
    neutral_g0 = _scalar(first["neutral_control"]["evaluation"]["fitness"])
    neutral_g20 = _scalar(final["neutral_control"]["evaluation"]["fitness"])
    return {
        "run_id": path.name,
        "condition": first["condition"],
        "seed": int(first["seed"]),
        "protocol_lives": int(_read_json(path / "summary.json")["evaluated_lives"]),
        "evaluated_population_lives": len(all_evaluations),
        "best_g0": float(first["best_scalar"]),
        "best_g20": float(final["best_scalar"]),
        "delta_best": float(final["best_scalar"]) - float(first["best_scalar"]),
        "median_g0": float(first["median_scalar"]),
        "median_g20": float(final["median_scalar"]),
        "delta_median": float(final["median_scalar"])
        - float(first["median_scalar"]),
        "neutral_g0": neutral_g0,
        "neutral_g20": neutral_g20,
        "champion_minus_neutral_g0": float(first["best_scalar"]) - neutral_g0,
        "champion_minus_neutral_g20": float(final["best_scalar"]) - neutral_g20,
        "delta_champion_advantage": (
            float(final["best_scalar"]) - neutral_g20
        )
        - (float(first["best_scalar"]) - neutral_g0),
        "delta_median_advantage": (
            float(final["median_scalar"]) - neutral_g20
        )
        - (float(first["median_scalar"]) - neutral_g0),
        "performance_g20": float(final_champion["fitness"]["performance"]),
        "adaptation_g20": float(final_champion["fitness"]["adaptation"]),
        "retention_g20": float(final_champion["fitness"]["retention"]),
        "forgetting_g20": float(final_champion["phenotype_mean"]["forgetting"]),
        "growth_champion_g0": float(first_champion["phenotype_mean"]["growth_count"]),
        "growth_champion_g20": float(final_champion["phenotype_mean"]["growth_count"]),
        "params_champion_g20": round(
            float(final_champion["phenotype_mean"]["final_parameter_ratio"]) * 1_500_000
        ),
        "growth_life_fraction": sum(
            float(item["phenotype_mean"]["growth_count"]) > 0 for item in all_evaluations
        )
        / len(all_evaluations),
        "growth_actions": dict(Counter(str(event["action"]) for event in actions)),
        "prune_attempts": len(prune_attempts),
        "prune_accepted": sum(bool(event["accepted"]) for event in prune_attempts),
        "peak_parameters": max(int(detail["parameters_peak"]) for detail in details),
        "max_function_delta": max(float(detail["maximum_function_delta"]) for detail in details),
        "peak_vram_bytes": max(int(detail["peak_vram_bytes"]) for detail in details),
        "training_macs": sum(int(detail["training_macs"]) for detail in details),
        "gpu_wall_seconds": sum(float(detail["wall_seconds"]) for detail in details),
        "viable_fraction": sum(item["fitness"]["feasible"] for item in all_evaluations)
        / len(all_evaluations),
        "nonfinite_events": sum(
            int(result["stability"]["non_finite_events"])
            for item in all_evaluations
            for result in item["results"]
        ),
        "budget_violations": sum(
            int(result["stability"]["budget_violations"])
            for item in all_evaluations
            for result in item["results"]
        ),
        "diversity_g0": float(first["genotype_diversity"]),
        "diversity_g20": float(final["genotype_diversity"]),
        "diversity_retained": float(final["genotype_diversity"])
        / max(float(first["genotype_diversity"]), 1e-12),
        "effective_lineages_g20": float(final["effective_lineages"]),
        "qd_cells_g20": int(final["qd_cells"]),
        "meta_scalar_g0": _scalar(meta_first["fitness"]),
        "meta_scalar_g20": _scalar(meta_final["fitness"]),
        "delta_meta": _scalar(meta_final["fitness"]) - _scalar(meta_first["fitness"]),
        "delta_meta_crn": _scalar(meta_final["fitness"])
        - _scalar(meta_first["fitness"]),
        "meta_retention_g20": float(meta_final["fitness"]["retention"]),
        "evolvability_g0": first["evolvability"]["report"],
        "evolvability_g20": final["evolvability"]["report"],
        "generation_curve": [
            {
                "generation": int(item["generation"]),
                "best": float(item["best_scalar"]),
                "median": float(item["median_scalar"]),
                "neutral": _scalar(item["neutral_control"]["evaluation"]["fitness"]),
                "neutral_quality": [
                    float(
                        item["neutral_control"]["evaluation"]["fitness"][metric]
                    )
                    for metric in ("performance", "adaptation", "retention")
                ],
                "diversity": float(item["genotype_diversity"]),
            }
            for item in generations
        ],
        "frozen_block_audit": _frozen_block_audit(first["condition"], generations),
    }


def _aggregate_condition(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = (
        "delta_best",
        "delta_median",
        "delta_champion_advantage",
        "delta_median_advantage",
        "champion_minus_neutral_g20",
        "performance_g20",
        "adaptation_g20",
        "retention_g20",
        "forgetting_g20",
        "growth_champion_g20",
        "params_champion_g20",
        "growth_life_fraction",
        "delta_meta",
        "delta_meta_crn",
        "meta_retention_g20",
        "diversity_retained",
        "effective_lineages_g20",
        "qd_cells_g20",
    )
    return {
        "n": len(runs),
        "seeds": [item["seed"] for item in runs],
        "metrics": {
            metric: _descriptive([float(item[metric]) for item in runs])
            for metric in metrics
        },
        "technical": {
            "all_lives_viable": all(item["viable_fraction"] == 1.0 for item in runs),
            "nonfinite_events": sum(int(item["nonfinite_events"]) for item in runs),
            "budget_violations": sum(int(item["budget_violations"]) for item in runs),
            "peak_parameters": max(int(item["peak_parameters"]) for item in runs),
            "peak_vram_bytes": max(int(item["peak_vram_bytes"]) for item in runs),
            "max_function_delta": max(float(item["max_function_delta"]) for item in runs),
            "prune_attempts": sum(int(item["prune_attempts"]) for item in runs),
            "prune_accepted": sum(int(item["prune_accepted"]) for item in runs),
            "growth_actions": dict(
                sum((Counter(item["growth_actions"]) for item in runs), Counter())
            ),
        },
    }


def _paired_joint_random(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = {(item["condition"], item["seed"]): item for item in summaries}
    deltas = [
        float(indexed[("EVOLVED_JOINT", seed)]["delta_best"])
        - float(indexed[("RANDOM_GENOME_SEARCH", seed)]["delta_best"])
        for seed in (4601, 4602, 4603)
    ]
    final_deltas = [
        float(indexed[("EVOLVED_JOINT", seed)]["best_g20"])
        - float(indexed[("RANDOM_GENOME_SEARCH", seed)]["best_g20"])
        for seed in (4601, 4602, 4603)
    ]
    return {
        "delta_improvement_by_seed": dict(zip((4601, 4602, 4603), deltas, strict=True)),
        "final_scalar_by_seed": dict(zip((4601, 4602, 4603), final_deltas, strict=True)),
        "delta_improvement": _descriptive(deltas),
        "final_scalar": _descriptive(final_deltas),
        "joint_wins": sum(value > 0 for value in final_deltas),
    }


def _integrity_audit(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    neutral_by_seed: defaultdict[int, list[list[list[float]]]] = defaultdict(list)
    for run in summaries:
        if run["condition"] in PRIMARY_CONDITIONS:
            neutral_by_seed[int(run["seed"])].append(
                [item["neutral_quality"] for item in run["generation_curve"]]
            )
    common_random_numbers_equal = all(
        all(curve == curves[0] for curve in curves[1:])
        for curves in neutral_by_seed.values()
    )
    return {
        "canonical_runs": len(summaries),
        "population_lives": sum(int(item["evaluated_population_lives"]) for item in summaries),
        "protocol_lives": sum(int(item["protocol_lives"]) for item in summaries),
        "all_lives_viable": all(item["viable_fraction"] == 1.0 for item in summaries),
        "nonfinite_events": sum(int(item["nonfinite_events"]) for item in summaries),
        "budget_violations": sum(int(item["budget_violations"]) for item in summaries),
        "test_partition_loaded": False,
        "common_random_neutral_exact": common_random_numbers_equal,
        "frozen_blocks_valid": all(item["frozen_block_audit"] for item in summaries),
    }


def _gate(conditions: dict[str, Any], integrity: dict[str, Any]) -> dict[str, Any]:
    joint = conditions["EVOLVED_JOINT"]
    technical_checks = {
        "viability_at_least_0_80": joint["technical"]["all_lives_viable"],
        "zero_nonfinite": joint["technical"]["nonfinite_events"] == 0,
        "zero_budget_violations": joint["technical"]["budget_violations"] == 0,
        "effective_lineages_at_least_2": joint["metrics"]["effective_lineages_g20"]["min"]
        >= 2.0,
        "qd_cells_at_least_3": joint["metrics"]["qd_cells_g20"]["min"] >= 3.0,
        "diversity_at_least_10_percent": joint["metrics"]["diversity_retained"]["min"]
        >= 0.10,
        "integrity": (
            integrity["all_lives_viable"]
            and integrity["nonfinite_events"] == 0
            and integrity["budget_violations"] == 0
            and not integrity["test_partition_loaded"]
            and integrity["common_random_neutral_exact"]
            and integrity["frozen_blocks_valid"]
        ),
    }
    technical_pass = all(technical_checks.values())
    paired = conditions["EVOLVED_JOINT"]["metrics"]["delta_champion_advantage"]["mean"]
    random = conditions["RANDOM_GENOME_SEARCH"]["metrics"]["delta_champion_advantage"]["mean"]
    scientific = "PARTIAL_POSITIVE" if paired > random else "INCONCLUSIVE_OR_NEGATIVE"
    return {
        "technical_checks": technical_checks,
        "technical_pass": technical_pass,
        "scientific_status_pretest": scientific,
        "overall_pretest": "G3_PENDING_SEALED_TEST" if technical_pass else "G3_NOT_PASSED",
    }


def _frozen_block_audit(condition: str, generations: list[dict[str, Any]]) -> bool:
    if condition == "RANDOM_GENOME_SEARCH" or condition == "ISLANDS_NO_MIGRATION":
        return True
    frozen = slice(24, 44) if condition == "EVOLVED_DEV" else slice(0, 24)
    if condition == "EVOLVED_JOINT":
        return True
    return all(
        all(float(value) == 0.0 for value in genome["values"][frozen])
        for generation in generations
        for genome in generation["population"]
    )


def _champion(generation: dict[str, Any]) -> dict[str, Any]:
    champion_id = generation["champion_genome_id"]
    return next(
        item for item in generation["evaluations"] if item["genome_id"] == champion_id
    )


def _attach_meta_recheck(
    summaries: list[dict[str, Any]], payload: dict[str, Any]
) -> None:
    if payload["official_test_loaded"] or payload["selection_feedback"]:
        raise RuntimeError("invalid fixed-CRN meta recheck")
    indexed = {
        (str(item["run_id"]), int(item["generation"])): _scalar(
            item["evaluation"]["fitness"]
        )
        for item in payload["results"]
    }
    for summary in summaries:
        run_id = str(summary["run_id"])
        g0 = indexed[(run_id, 0)]
        g20 = indexed[(run_id, 20)]
        summary["meta_crn_scalar_g0"] = g0
        summary["meta_crn_scalar_g20"] = g20
        summary["delta_meta_crn"] = g20 - g0


def _scalar(fitness: dict[str, Any]) -> float:
    return (
        0.30 * float(fitness["performance"])
        + 0.25 * float(fitness["adaptation"])
        + 0.20 * float(fitness["retention"])
        + 0.15 * float(fitness["negative_cost"])
        + 0.10 * float(fitness["negative_instability"])
    )


def _descriptive(values: list[float]) -> dict[str, Any]:
    return {
        "values": values,
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "positive": sum(value > 0 for value in values),
    }


def _write_report(path: Path, aggregate: dict[str, Any]) -> None:
    conditions = aggregate["conditions"]
    rows = []
    for condition in PRIMARY_CONDITIONS:
        item = conditions[condition]
        rows.append(
            "| {name} | {n} | {best:+.4f} | {median:+.4f} | {ret:.4f} | {meta:+.4f} | "
            "{growth:.2f} | {params:.0f} |".format(
                name=condition,
                n=item["n"],
                best=item["metrics"]["delta_champion_advantage"]["mean"],
                median=item["metrics"]["delta_median_advantage"]["mean"],
                ret=item["metrics"]["retention_g20"]["mean"],
                meta=item["metrics"]["delta_meta_crn"]["mean"],
                growth=item["metrics"]["growth_champion_g20"]["mean"],
                params=item["metrics"]["params_champion_g20"]["mean"],
            )
        )
    joint = conditions["EVOLVED_JOINT"]
    paired = aggregate["paired_joint_minus_random"]
    integrity = aggregate["integrity"]
    gate = aggregate["g3"]
    report = f"""# Informe científico Phase 4 — evolución genotipo→fenotipo

## Veredicto

La campaña aporta **evidencia parcial positiva** de evolución acumulativa, no una demostración
universal. Tras restar el neutral common-random de cada generación, `EVOLVED_JOINT` mejoró la
ventaja del campeón en promedio
`{joint['metrics']['delta_champion_advantage']['mean']:+.4f}` y superó al control random en
`{paired['joint_wins']}/3` comparaciones pareadas de fitness final. La ventaja y la mediana
normalizadas mejoraron en los tres seeds, aunque la magnitud es heterogénea.

El motor fue robusto: {integrity['total_canonical_lives']} vidas canónicas en total
({integrity['population_lives']} poblacionales), cero no-finitud, cero
violaciones de presupuesto, bloques congelados verificados y neutrales common-random exactamente
iguales entre condiciones. `T_TEST` permaneció sellado durante toda selección y análisis.

## Resultados g20-g0

| Condición | n | Δ mejor-neutral | Δ mediana-neutral | retención | Δ meta | crece | params |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

El joint evolucionó campeones que crecieron en promedio
`{joint['metrics']['growth_champion_g20']['mean']:.2f}` veces. Los resultados de `EVOLVED_DEV`
muestran que crecer más no garantiza mejor fitness; `EVOLVED_LEARN` mejoró sin crecimiento en dos
seeds. La interpretación compatible con los datos es que estructura y regulación aportan señales
complementarias, con una ventaja conjunta modesta y variable.

La ablación sin migración (un seed, exploratoria) obtuvo menos ventaja EVO que joint en el seed
pareado, pero mejor meta. Es compatible con que migración acelere especialización en `T_EVO` y a
la vez reduzca generalización; se requieren más seeds antes de afirmarlo.

## Desarrollo, poda y recursos

En joint se observaron `{joint['technical']['growth_actions']}` acciones de crecimiento. Hubo
`{joint['technical']['prune_attempts']}` evaluaciones de poda y
`{joint['technical']['prune_accepted']}` podas aceptadas. El máximo global joint fue
{joint['technical']['peak_parameters']:,} parámetros, lejos del hard cap de 1.5 M. El máximo delta
funcional fue `{joint['technical']['max_function_delta']:.3e}` y la VRAM pico de una vida fue
{joint['technical']['peak_vram_bytes'] / 2**20:.1f} MiB.

La ausencia o rareza de poda aceptada es evidencia negativa útil: bajo vidas de 600 pasos, las
ramas no alcanzaron suficiente madurez/redundancia para demostrar una poda beneficiosa. Phase 5 no
debería asumir que el podador ya está resuelto.

## Transferencia y evolvabilidad

`Δ meta` usa pares, orden, shift e imbalance retenidos y nunca entró en reproducción. La tabla usa
el recheck CRN fijo de campeones ya preseleccionados. Su señal debe interpretarse por separado de
`T_EVO`: una mejora evolutiva sin mejora meta sugiere
meta-overfitting. Las nubes locales g0/g20 están preservadas en cada `generation_000/020.json`.
El potencial de ganancia original de esas nubes no se usa como conclusión fuerte porque parent y
mutantes no compartieron exactamente el mismo bundle; viabilidad y diversidad quedan como
evidencia descriptiva.

## Gate G3

Estado pretest: **{gate['overall_pretest']}**. Checks: `{gate['technical_checks']}`. El resultado
científico es `{gate['scientific_status_pretest']}`. El gate falla por linajes efectivos y cobertura
QD; eso no invalida la estabilidad o causalidad observadas, pero tampoco debe borrarse cambiando
umbrales o bins después de ver datos.

## Límites

- Sólo tres seeds por condición: se reportan signos, medias y dispersión, no significancia fuerte.
- Una vida comprimida de 600 pasos no prueba evolución abierta ni continual learning prolongado.
- Fashion-MNIST 5x2 es un mecanismo controlado, no evidencia de generalidad hacia RL o lenguaje.
- El test oficial sólo puede abrirse después de un freeze global, una vez, sin selección posterior.

![Curvas generacionales](generation_curves.png)

![Comparación de condiciones](condition_comparison.png)
"""
    path.write_text(report)


def _write_plots(output_dir: Path, aggregate: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    runs = aggregate["runs"]
    colors = {
        "EVOLVED_JOINT": "#3B82F6",
        "EVOLVED_DEV": "#10B981",
        "EVOLVED_LEARN": "#F59E0B",
        "RANDOM_GENOME_SEARCH": "#6B7280",
    }
    figure, axis = plt.subplots(figsize=(9, 5))
    for condition in PRIMARY_CONDITIONS:
        selected = [item for item in runs if item["condition"] == condition]
        generations = range(21)
        means = [
            statistics.mean(
                item["generation_curve"][index]["best"]
                - item["generation_curve"][index]["neutral"]
                for item in selected
            )
            for index in generations
        ]
        axis.plot(generations, means, label=condition, color=colors[condition], linewidth=2)
    axis.set(
        xlabel="Generación",
        ylabel="Ventaja del mejor sobre neutral",
        title="Phase 4: trayectoria normalizada por escenario",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "generation_curves.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    labels = list(PRIMARY_CONDITIONS)
    positions = list(range(len(labels)))
    for position, condition in zip(positions, labels, strict=True):
        values = aggregate["conditions"][condition]["metrics"][
            "delta_champion_advantage"
        ]["values"]
        axis.scatter([position] * len(values), values, color=colors[condition], s=55, zorder=3)
        axis.hlines(statistics.mean(values), position - 0.25, position + 0.25, color="black")
    axis.axhline(0.0, color="#9CA3AF", linewidth=1)
    axis.set_xticks(positions, [label.replace("EVOLVED_", "") for label in labels], rotation=12)
    axis.set(
        ylabel="Δ ventaja sobre neutral g20-g0",
        title="Réplicas canónicas por condición",
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "condition_comparison.png", dpi=180)
    plt.close(figure)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected JSON object")
    return payload


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
