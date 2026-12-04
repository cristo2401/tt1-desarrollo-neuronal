"""Análisis confirmatorio pareado y gate científico de Phase 4.6."""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from neurodev_phase46.io import canonical_sha256, read_json, read_jsonl, write_json

METRICS = ("scalar_control", "performance", "adaptation", "retention")


def analyze_campaign(campaign: Path, config: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(campaign / "lives.jsonl")
    if not rows:
        raise RuntimeError("canonical Phase 4.6 campaign contains no lives")
    manifest = read_json(campaign / "manifest.json")
    pruning = read_json(campaign / "pruning_probe.json")
    expected = (
        len(config["evaluation"]["families"])
        * len(config["source_seeds"])
        * len(config["evaluation"]["evaluation_seeds"])
        * len(config["evaluation"]["conditions"])
    )
    families: dict[str, Any] = {}
    for family in config["evaluation"]["families"]:
        selected = [row for row in rows if row["family"] == family]
        families[str(family)] = {
            "conditions": {
                str(condition): _condition_summary(selected, str(condition))
                for condition in config["evaluation"]["conditions"]
            },
            "learned_minus_heuristic_g20": _paired(
                selected, "LEARNED_SAFE", "HEURISTIC_G20_DEV"
            ),
            "learned_minus_random": _paired(selected, "LEARNED_SAFE", "RANDOM_SAFE"),
            "learned_minus_no_growth": _paired(selected, "LEARNED_SAFE", "NO_GROWTH"),
            "learned_minus_static": _paired(selected, "LEARNED_SAFE", "STATIC_MATCHED"),
            "learned_g20_minus_learned": _paired(
                selected, "LEARNED_SAFE_G20_LEARN", "LEARNED_SAFE"
            ),
            "g20_learning_only": _paired(selected, "G20_LEARN_ONLY", "NO_GROWTH"),
        }
    pruning_summary = _pruning_summary(pruning["rows"])
    learned_rows = [row for row in rows if row["condition"] == "LEARNED_SAFE"]
    random_rows = [row for row in rows if row["condition"] == "RANDOM_SAFE"]
    structural_rows = [*learned_rows, *random_rows]
    accepted_function_deltas = [
        float(event["outcome"]["function_delta"])
        for row in structural_rows
        for event in row["detail"]["action_events"]
        if bool(event["outcome"]["committed"])
    ]
    integrity = {
        "expected_lives": expected,
        "observed_lives": len(rows),
        "unique_records": len({str(row["record_key"]) for row in rows}),
        "all_feasible": all(bool(row["metrics"]["feasible"]) for row in rows),
        "nonfinite_events": sum(
            int(row["metrics"]["stability"]["non_finite_events"]) for row in rows
        ),
        "budget_violations": sum(
            int(row["metrics"]["stability"]["budget_violations"]) for row in rows
        ),
        "controller_updates": sum(bool(row["controller_updated"]) for row in rows),
        "controller_state_mismatches": sum(
            row["controller_state_before"] != row["controller_state_after"] for row in rows
        ),
        "maximum_accepted_function_delta": max(accepted_function_deltas, default=0.0),
        "official_test_used": bool(manifest["official_test_used"]),
        "validation_used": bool(manifest["validation_used"]),
        "records_hash_matches": canonical_sha256(rows) == manifest["records_sha256"],
        "pruning_rows_hash_matches": canonical_sha256(pruning["rows"])
        == pruning["rows_sha256"],
    }
    gate_config = config["gate"]
    random_positive = sum(
        float(families[str(family)]["learned_minus_random"]["scalar_control"]["mean"])
        > 0.0
        for family in config["evaluation"]["families"]
    )
    fashion = families["fashion_meta"]
    k49_delta = float(
        families["k49lt"]["learned_minus_no_growth"]["scalar_control"]["mean"]
    )
    cifar_delta = float(
        families["cifar100"]["learned_minus_no_growth"]["scalar_control"]["mean"]
    )
    parameter_ratio = _paired_parameter_ratio(
        rows, "LEARNED_SAFE", "HEURISTIC_G20_DEV"
    )
    integrity_passed = (
        integrity["observed_lives"] == expected
        and integrity["unique_records"] == expected
        and integrity["all_feasible"]
        and integrity["nonfinite_events"] == 0
        and integrity["budget_violations"] == 0
        and integrity["controller_updates"] == 0
        and integrity["controller_state_mismatches"] == 0
        and float(integrity["maximum_accepted_function_delta"])
        <= float(config["structure"]["function_tolerance"])
        and not integrity["official_test_used"]
        and not integrity["validation_used"]
        and integrity["records_hash_matches"]
        and integrity["pruning_rows_hash_matches"]
    )
    scientific_checks = {
        "fashion_learned_above_g20_heuristic": float(
            fashion["learned_minus_heuristic_g20"]["scalar_control"]["mean"]
        )
        > float(gate_config["minimum_fashion_learned_minus_g20_dev"]),
        "learned_above_random_required_domains": random_positive
        >= int(gate_config["minimum_domains_learned_over_random"]),
        "zero_shot_noninferiority_k49": k49_delta
        >= float(gate_config["zero_shot_no_growth_noninferiority_margin"]),
        "zero_shot_noninferiority_cifar100": cifar_delta
        >= float(gate_config["zero_shot_no_growth_noninferiority_margin"]),
        "parameter_steps_within_margin": parameter_ratio["mean"]
        <= float(gate_config["maximum_parameter_steps_ratio_vs_g20_dev"]),
        "fashion_beats_static_required_fraction": float(
            fashion["learned_minus_static"]["scalar_control"]["positive_fraction"]
        )
        >= float(gate_config["minimum_fashion_static_matched_wins_fraction"]),
        "dormant_prune_rate": pruning_summary["dormant_prune_rate"]
        >= float(gate_config["minimum_dormant_prune_rate"]),
        "active_false_positive_rate": pruning_summary["active_false_positive_rate"]
        <= float(gate_config["maximum_active_prune_false_positive_rate"]),
        "accepted_prune_damage": pruning_summary["maximum_accepted_damage"]
        <= float(gate_config["maximum_accepted_prune_damage"]),
    }
    if not integrity_passed:
        verdict = "INVALID"
    elif all(scientific_checks.values()):
        verdict = "P4_6_PASSED"
    elif any(
        scientific_checks[key]
        for key in (
            "fashion_learned_above_g20_heuristic",
            "learned_above_random_required_domains",
            "zero_shot_noninferiority_k49",
            "zero_shot_noninferiority_cifar100",
        )
    ):
        verdict = "PARTIAL_POSITIVE"
    else:
        verdict = "NEGATIVE_VALID"
    action_summary = {
        "learned": _action_summary(learned_rows),
        "random": _action_summary(random_rows),
    }
    result: dict[str, Any] = {
        "schema_version": "4.6.0",
        "campaign": str(campaign),
        "integrity": {**integrity, "passed": integrity_passed},
        "families": families,
        "action_summary": action_summary,
        "pruning": pruning_summary,
        "cross_domain": {
            "learned_above_random_domains": random_positive,
            "parameter_steps_ratio_learned_vs_g20_heuristic": parameter_ratio,
            "k49_learned_minus_no_growth": k49_delta,
            "cifar100_learned_minus_no_growth": cifar_delta,
        },
        "scientific_checks": scientific_checks,
        "gate": verdict,
    }
    result["analysis_sha256"] = canonical_sha256(result)
    analysis_dir = campaign / "analysis"
    write_json(analysis_dir / "aggregate.json", result)
    _plot_domain_effects(result, analysis_dir / "learned_effects_by_domain.png")
    _plot_actions(result, analysis_dir / "structural_actions.png")
    (analysis_dir / "SCIENTIFIC_REPORT.md").write_text(
        _scientific_report(result), encoding="utf-8"
    )
    return result


def _condition_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition]
    result: dict[str, Any] = {
        metric: _summary([float(row["metrics"][metric]) for row in selected])
        for metric in METRICS
    }
    result.update(
        {
            "n": len(selected),
            "parameters_final": _summary(
                [float(row["detail"]["parameters_final"]) for row in selected]
            ),
            "parameter_steps": _summary(
                [float(row["detail"]["parameter_steps"]) for row in selected]
            ),
            "training_macs": _summary(
                [float(row["detail"]["training_macs"]) for row in selected]
            ),
            "peak_vram_bytes": _summary(
                [float(row["detail"]["peak_vram_bytes"]) for row in selected]
            ),
            "wall_seconds": _summary(
                [float(row["detail"]["wall_seconds"]) for row in selected]
            ),
        }
    )
    return result


def _paired(
    rows: list[dict[str, Any]], left: str, right: str
) -> dict[str, dict[str, Any]]:
    index = {
        (
            str(row["family"]),
            int(row["source_seed"]),
            int(row["evaluation_seed"]),
            str(row["condition"]),
        ): row
        for row in rows
    }
    cells = sorted({key[:3] for key in index})
    output: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        values = [
            float(index[(*cell, left)]["metrics"][metric])
            - float(index[(*cell, right)]["metrics"][metric])
            for cell in cells
            if (*cell, left) in index and (*cell, right) in index
        ]
        output[metric] = _effect(values)
    return output


def _paired_parameter_ratio(
    rows: list[dict[str, Any]], left: str, right: str
) -> dict[str, Any]:
    index = {
        (
            str(row["family"]),
            int(row["source_seed"]),
            int(row["evaluation_seed"]),
            str(row["condition"]),
        ): row
        for row in rows
    }
    cells = sorted({key[:3] for key in index})
    values = [
        float(index[(*cell, left)]["detail"]["parameter_steps"])
        / max(1.0, float(index[(*cell, right)]["detail"]["parameter_steps"]))
        for cell in cells
        if (*cell, left) in index and (*cell, right) in index
    ]
    return _effect(values)


def _action_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    events = [event for row in rows for event in row["detail"].get("action_events", [])]
    counts = Counter(str(event["action"]) for event in events)
    committed = Counter(
        str(event["action"]) for event in events if bool(event["outcome"]["committed"])
    )
    ood = sum(int(row.get("policy_audit", {}).get("ood_count", 0)) for row in rows)
    return {
        "lives": len(rows),
        "decisions": len(events),
        "counts": dict(sorted(counts.items())),
        "committed": dict(sorted(committed.items())),
        "noop_rate": counts["NOOP"] / len(events) if events else 0.0,
        "ood_fallbacks": ood,
        "ood_rate": ood / len(events) if events else 0.0,
        "mean_structural_actions_per_life": sum(
            action != "NOOP" for action in counts.elements()
        )
        / max(1, len(rows)),
    }


def _pruning_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dormant = [row for row in rows if row["branch_type"] == "dormant"]
    active = [row for row in rows if row["branch_type"] == "active_control"]
    accepted = [row for row in rows if bool(row["accepted"])]
    return {
        "rows": len(rows),
        "dormant": len(dormant),
        "active": len(active),
        "dormant_prune_rate": sum(bool(row["accepted"]) for row in dormant)
        / max(1, len(dormant)),
        "active_false_positive_rate": sum(bool(row["accepted"]) for row in active)
        / max(1, len(active)),
        "maximum_accepted_damage": max(
            (float(row["damage"]) for row in accepted), default=0.0
        ),
        "ood_rate": sum(bool(row["ood"]) for row in rows) / max(1, len(rows)),
        "selection_counts": dict(
            sorted(Counter(str(row["selected_action"]) for row in rows).items())
        ),
    }


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "median": math.nan}
    ordered = sorted(values)
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "n": len(values),
        "mean": mean,
        "sd": math.sqrt(variance),
        "median": median,
    }


def _effect(values: list[float]) -> dict[str, Any]:
    low, high = _bootstrap_interval(values)
    return {
        **_summary(values),
        "ci95_bootstrap": [low, high],
        "positive_fraction": sum(value > 0.0 for value in values) / len(values)
        if values
        else 0.0,
        "values": values,
    }


def _bootstrap_interval(values: list[float], draws: int = 10_000) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    randomizer = random.Random(460046)
    means = sorted(
        sum(randomizer.choice(values) for _ in values) / len(values) for _ in range(draws)
    )
    return means[round(0.025 * (draws - 1))], means[round(0.975 * (draws - 1))]


def _plot_domain_effects(result: dict[str, Any], path: Path) -> None:
    families = list(result["families"])
    comparisons = (
        ("learned_minus_heuristic_g20", "vs heurística g20"),
        ("learned_minus_random", "vs random-safe"),
        ("learned_minus_no_growth", "vs no-growth"),
        ("learned_minus_static", "vs estática pareada"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for axis, (key, label) in zip(axes.flat, comparisons, strict=True):
        effects = [result["families"][family][key]["scalar_control"] for family in families]
        means = [float(item["mean"]) for item in effects]
        colors = ["#2a9d8f" if value > 0 else "#e76f51" for value in means]
        axis.bar(families, means, color=colors)
        axis.axhline(0.0, color="black", linewidth=1)
        axis.set_title(label)
        axis.tick_params(axis="x", rotation=25)
    figure.supylabel("Δ fitness escalar pareado")
    figure.suptitle("Phase 4.6 — efecto del controlador aprendido por dominio")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_actions(result: dict[str, Any], path: Path) -> None:
    actions = ("NOOP", "WIDEN", "ADD_BLOCK", "PRUNE")
    learned = result["action_summary"]["learned"]["counts"]
    random_counts = result["action_summary"]["random"]["counts"]
    x = range(len(actions))
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.bar(
        [value - 0.18 for value in x],
        [learned.get(a, 0) for a in actions],
        0.36,
        label="learned",
    )
    axis.bar(
        [value + 0.18 for value in x],
        [random_counts.get(a, 0) for a in actions],
        0.36,
        label="random",
    )
    axis.set_xticks(list(x), actions)
    axis.set_ylabel("decisiones")
    axis.set_title("Abstención y acciones estructurales")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _scientific_report(result: dict[str, Any]) -> str:
    gate = result["gate"]
    fashion = result["families"]["fashion_meta"]
    actions = result["action_summary"]["learned"]
    cross = result["cross_domain"]
    checks = result["scientific_checks"]
    failed = [key for key, passed in checks.items() if not passed]
    return f"""# Informe científico — Phase 4.6

## Veredicto

**{gate}**. Integridad experimental:
{'válida' if result['integrity']['passed'] else 'inválida'}.

## Resultado primario

En Fashion T_META, `LEARNED_SAFE - HEURISTIC_G20_DEV` fue
{fashion['learned_minus_heuristic_g20']['scalar_control']['mean']:+.6f} de fitness escalar pareado.
Frente a `RANDOM_SAFE`, el controlador fue positivo en
{cross['learned_above_random_domains']} de 5 familias. La razón media de parámetros-paso frente a
la heurística g20 fue {cross['parameter_steps_ratio_learned_vs_g20_heuristic']['mean']:.4f}.

## Comportamiento estructural

El controlador tomó {actions['decisions']} decisiones, con tasa NOOP {actions['noop_rate']:.2%},
{actions['ood_fallbacks']} abstenciones OOD ({actions['ood_rate']:.2%}) y
{actions['mean_structural_actions_per_life']:.3f} acciones no-NOOP por vida.

La sonda dirigida podó {result['pruning']['dormant_prune_rate']:.2%} de ramas dormidas y tuvo
{result['pruning']['active_false_positive_rate']:.2%} de falsos positivos activos. El máximo daño
aceptado fue {result['pruning']['maximum_accepted_damage']:.6f}.

## Gate

Checks no satisfechos: {', '.join(failed) if failed else 'ninguno'}.

## Alcance de la evidencia

La recompensa de descubrimiento es factual y diferida bajo asignación aleatoria con propensiones
conocidas e IPW. Por ello sustenta predicción de utilidad condicional y comparación confirmatoria de
la política congelada; no identifica el efecto causal individual de cada acción frente a una sombra
contrafactual. No se usó test oficial ni el split denominado validation.
"""
