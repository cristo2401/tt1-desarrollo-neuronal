"""Análisis confirmatorio y gate Phase 4.7."""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from neurodev_phase46.io import canonical_sha256, read_json, read_jsonl, write_json

METRICS = ("scalar_control", "performance", "adaptation", "retention")


def analyze(campaign: Path, config: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(campaign / "lives.jsonl")
    manifest = read_json(campaign / "manifest.json")
    pruning = read_json(campaign / "pruning_probe.json")
    expected = (
        len(config["evaluation"]["families"])
        * len(config["source_seeds"])
        * len(config["evaluation"]["seeds"])
        * len(config["evaluation"]["conditions"])
    )
    families: dict[str, Any] = {}
    for family in config["evaluation"]["families"]:
        selected = [row for row in rows if row["family"] == family]
        families[str(family)] = {
            "conditions": {
                str(condition): _condition(selected, str(condition))
                for condition in config["evaluation"]["conditions"]
            },
            "p47_minus_p46": _paired(selected, "LEARNED47_SAFE", "LEARNED46_SAFE"),
            "p47_minus_heuristic": _paired(
                selected, "LEARNED47_SAFE", "HEURISTIC_G20_DEV"
            ),
            "p47_minus_no_growth": _paired(selected, "LEARNED47_SAFE", "NO_GROWTH"),
            "p47_minus_random": _paired(selected, "LEARNED47_SAFE", "RANDOM47_SAFE"),
            "p47_minus_static": _paired(selected, "LEARNED47_SAFE", "STATIC47_MATCHED"),
            "g20_on_p47": _paired(
                selected, "LEARNED47_G20_LEARN", "LEARNED47_SAFE"
            ),
        }
    pruning_summary = _pruning(pruning["rows"])
    structural = [
        row
        for row in rows
        if row["condition"] in {"LEARNED47_SAFE", "RANDOM47_SAFE"}
    ]
    deltas = [
        float(event["outcome"]["function_delta"])
        for row in structural
        for event in row["detail"]["action_events"]
        if bool(event["outcome"]["committed"])
    ]
    integrity = {
        "expected_lives": expected,
        "observed_lives": len(rows),
        "unique_lives": len({row["record_key"] for row in rows}),
        "all_feasible": all(bool(row["metrics"]["feasible"]) for row in rows),
        "nonfinite_events": sum(
            int(row["metrics"]["stability"]["non_finite_events"]) for row in rows
        ),
        "budget_violations": sum(
            int(row["metrics"]["stability"]["budget_violations"]) for row in rows
        ),
        "controller_updates": sum(bool(row["controller_updated"]) for row in rows),
        "maximum_committed_function_delta": max(deltas, default=0.0),
        "records_hash_matches": canonical_sha256(rows) == manifest["records_sha256"],
        "pruning_hash_matches": canonical_sha256(pruning["rows"])
        == pruning["rows_sha256"],
        "official_test_used": manifest["official_test_used"],
        "validation_used": manifest["validation_used"],
    }
    integrity_passed = (
        integrity["observed_lives"] == expected
        and integrity["unique_lives"] == expected
        and integrity["all_feasible"]
        and integrity["nonfinite_events"] == 0
        and integrity["budget_violations"] == 0
        and integrity["controller_updates"] == 0
        and float(integrity["maximum_committed_function_delta"])
        <= float(config["structure"]["function_tolerance"])
        and integrity["records_hash_matches"]
        and integrity["pruning_hash_matches"]
        and not integrity["official_test_used"]
        and not integrity["validation_used"]
    )
    random_wins = sum(
        float(families[str(family)]["p47_minus_random"]["scalar_control"]["mean"]) > 0
        for family in config["evaluation"]["families"]
    )
    parameter_ratio = _parameter_ratio(rows, "LEARNED47_SAFE", "HEURISTIC_G20_DEV")
    gate = config["gate"]
    checks = {
        "fashion_above_p46": float(
            families["fashion_meta"]["p47_minus_p46"]["scalar_control"]["mean"]
        )
        > float(gate["minimum_fashion_vs_phase46"]),
        "fashion_above_heuristic": float(
            families["fashion_meta"]["p47_minus_heuristic"]["scalar_control"]["mean"]
        )
        > float(gate["minimum_fashion_vs_heuristic"]),
        "above_random_domains": random_wins >= int(gate["minimum_domains_over_random"]),
        "k49_noninferior": float(
            families["k49lt"]["p47_minus_no_growth"]["scalar_control"]["mean"]
        )
        >= float(gate["zero_shot_no_growth_noninferiority"]),
        "cifar_noninferior": float(
            families["cifar100"]["p47_minus_no_growth"]["scalar_control"]["mean"]
        )
        >= float(gate["zero_shot_no_growth_noninferiority"]),
        "parameter_steps_within_margin": float(parameter_ratio["mean"])
        <= float(gate["maximum_parameter_steps_ratio_vs_heuristic"]),
        "fashion_static_win_fraction": float(
            families["fashion_meta"]["p47_minus_static"]["scalar_control"][
                "positive_fraction"
            ]
        )
        >= float(gate["minimum_fashion_static_win_fraction"]),
        "dormant_prune_rate": pruning_summary["dormant_prune_rate"]
        >= float(gate["minimum_dormant_prune_rate"]),
        "active_false_positive_rate": pruning_summary["active_false_positive_rate"]
        <= float(gate["maximum_active_false_positive_rate"]),
        "accepted_prune_damage": pruning_summary["maximum_accepted_damage"]
        <= float(gate["maximum_accepted_prune_damage"]),
    }
    if not integrity_passed:
        verdict = "INVALID"
    elif all(checks.values()):
        verdict = "P4_7_PASSED"
    elif any(checks.values()):
        verdict = "PARTIAL_POSITIVE"
    else:
        verdict = "NEGATIVE_VALID"
    learned = [row for row in rows if row["condition"] == "LEARNED47_SAFE"]
    random_rows = [row for row in rows if row["condition"] == "RANDOM47_SAFE"]
    result: dict[str, Any] = {
        "schema_version": "4.7.0",
        "campaign": str(campaign),
        "integrity": {**integrity, "passed": integrity_passed},
        "families": families,
        "actions": {
            "learned47": _actions(learned),
            "random47": _actions(random_rows),
        },
        "pruning": pruning_summary,
        "cross_domain": {
            "domains_above_random": random_wins,
            "parameter_steps_ratio_vs_heuristic": parameter_ratio,
        },
        "scientific_checks": checks,
        "gate": verdict,
    }
    result["analysis_sha256"] = canonical_sha256(result)
    output = campaign / "analysis"
    write_json(output / "aggregate.json", result)
    _plot(result, output / "phase47_effects.png")
    (output / "SCIENTIFIC_REPORT.md").write_text(_report(result), encoding="utf-8")
    return result


def _condition(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == name]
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
            "wall_seconds": _summary(
                [float(row["detail"]["wall_seconds"]) for row in selected]
            ),
            "peak_vram_bytes": _summary(
                [float(row["detail"]["peak_vram_bytes"]) for row in selected]
            ),
        }
    )
    return result


def _paired(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    index = {
        (int(row["source_seed"]), int(row["evaluation_seed"]), str(row["condition"])): row
        for row in rows
    }
    cells = sorted({key[:2] for key in index})
    return {
        metric: _effect(
            [
                float(index[(*cell, left)]["metrics"][metric])
                - float(index[(*cell, right)]["metrics"][metric])
                for cell in cells
            ]
        )
        for metric in METRICS
    }


def _parameter_ratio(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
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
    return _effect(
        [
            float(index[(*cell, left)]["detail"]["parameter_steps"])
            / max(1.0, float(index[(*cell, right)]["detail"]["parameter_steps"]))
            for cell in cells
        ]
    )


def _actions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    events = [event for row in rows for event in row["detail"].get("action_events", [])]
    counts = Counter(str(event["action"]) for event in events)
    committed = Counter(
        str(event["action"]) for event in events if bool(event["outcome"]["committed"])
    )
    ood = sum(int((row.get("policy_audit") or {}).get("ood_count", 0)) for row in rows)
    return {
        "lives": len(rows),
        "decisions": len(events),
        "counts": dict(sorted(counts.items())),
        "committed": dict(sorted(committed.items())),
        "noop_rate": counts["NOOP"] / max(1, len(events)),
        "ood_count": ood,
        "ood_rate": ood / max(1, len(events)),
        "structural_actions_per_life": sum(
            action != "NOOP" for action in counts.elements()
        )
        / max(1, len(rows)),
    }


def _pruning(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dormant = [row for row in rows if row["branch_type"] == "dormant"]
    active = [row for row in rows if row["branch_type"] == "active_control"]
    accepted = [row for row in rows if bool(row["accepted"])]
    return {
        "rows": len(rows),
        "dormant_prune_rate": sum(bool(row["accepted"]) for row in dormant)
        / max(1, len(dormant)),
        "active_false_positive_rate": sum(bool(row["accepted"]) for row in active)
        / max(1, len(active)),
        "maximum_accepted_damage": max(
            (float(row["damage"]) for row in accepted), default=0.0
        ),
        "selection_counts": dict(
            sorted(Counter(str(row["selected_action"]) for row in rows).items())
        ),
        "dormant_redundancy": _summary(
            [float(row["redundancy"]) for row in dormant]
        ),
        "active_redundancy": _summary([float(row["redundancy"]) for row in active]),
    }


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "median": math.nan}
    ordered = sorted(values)
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
    middle = len(values) // 2
    median = (
        ordered[middle]
        if len(values) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {"n": len(values), "mean": mean, "sd": math.sqrt(variance), "median": median}


def _effect(values: list[float]) -> dict[str, Any]:
    low, high = _bootstrap(values)
    return {
        **_summary(values),
        "ci95_bootstrap": [low, high],
        "positive_fraction": sum(value > 0 for value in values) / max(1, len(values)),
        "values": values,
    }


def _bootstrap(values: list[float], draws: int = 10_000) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    rng = random.Random(470047)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return means[round(0.025 * (draws - 1))], means[round(0.975 * (draws - 1))]


def _plot(result: dict[str, Any], path: Path) -> None:
    families = list(result["families"])
    comparisons = (
        ("p47_minus_p46", "4.7 vs 4.6"),
        ("p47_minus_heuristic", "4.7 vs heurística"),
        ("p47_minus_no_growth", "4.7 vs no-growth"),
        ("p47_minus_static", "4.7 vs estática"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for axis, (key, title) in zip(axes.flat, comparisons, strict=True):
        means = [
            float(result["families"][family][key]["scalar_control"]["mean"])
            for family in families
        ]
        axis.bar(
            families,
            means,
            color=["#2a9d8f" if value > 0 else "#e76f51" for value in means],
        )
        axis.axhline(0, color="black", linewidth=1)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
    figure.supylabel("Δ fitness escalar pareado")
    figure.suptitle("Phase 4.7 — efectos confirmatorios")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _report(result: dict[str, Any]) -> str:
    fashion = result["families"]["fashion_meta"]
    failed = [key for key, value in result["scientific_checks"].items() if not value]
    return f"""# Informe científico — Phase 4.7

## Veredicto

**{result['gate']}**. Integridad: {'válida' if result['integrity']['passed'] else 'inválida'}.

En Fashion, 4.7 menos 4.6 fue
{fashion['p47_minus_p46']['scalar_control']['mean']:+.6f}; frente a la heurística fue
{fashion['p47_minus_heuristic']['scalar_control']['mean']:+.6f}. Superó a random en
{result['cross_domain']['domains_above_random']} de 5 familias y usó una razón media de
{result['cross_domain']['parameter_steps_ratio_vs_heuristic']['mean']:.4f} parámetros-paso frente
a la heurística.

La sonda podó {result['pruning']['dormant_prune_rate']:.2%} de ramas dormidas y
{result['pruning']['active_false_positive_rate']:.2%} de ramas activas.

Checks fallidos: {', '.join(failed) if failed else 'ninguno'}.

El reward es factual aleatorizado con propensión/IPW y no identifica efectos causales individuales.
No se usaron tests oficiales ni splits llamados validation.
"""

