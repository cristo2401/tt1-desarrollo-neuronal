"""Análisis confirmatorio de Phase 4.8."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from neurodev_phase46.io import canonical_sha256, read_json, read_jsonl, write_json
from neurodev_phase47.analysis import (
    _actions,
    _condition,
    _paired,
    _parameter_ratio,
    _pruning,
)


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
    for family_value in config["evaluation"]["families"]:
        family = str(family_value)
        selected = [row for row in rows if row["family"] == family]
        families[family] = {
            "conditions": {
                str(condition): _condition(selected, str(condition))
                for condition in config["evaluation"]["conditions"]
            },
            "rl_minus_offline": _paired(selected, "RL48_SAFE", "RL48_OFFLINE_ONLY"),
            "rl_minus_p475": _paired(selected, "RL48_SAFE", "LEARNED475_SAFE"),
            "rl_minus_p47": _paired(selected, "RL48_SAFE", "LEARNED47_SAFE"),
            "rl_minus_heuristic": _paired(selected, "RL48_SAFE", "HEURISTIC_G20_DEV"),
            "rl_minus_no_growth": _paired(selected, "RL48_SAFE", "NO_GROWTH"),
            "rl_minus_random": _paired(selected, "RL48_SAFE", "RANDOM48_SAFE"),
            "rl_minus_static": _paired(selected, "RL48_SAFE", "STATIC48_MATCHED"),
        }
    learned = [row for row in rows if row["condition"] == "RL48_SAFE"]
    random_rows = [row for row in rows if row["condition"] == "RANDOM48_SAFE"]
    structural = [
        row
        for row in rows
        if row["condition"]
        in {"RL48_SAFE", "RL48_OFFLINE_ONLY", "LEARNED475_SAFE", "RANDOM48_SAFE"}
    ]
    deltas = [
        float(event["outcome"]["function_delta"])
        for row in structural
        for event in row["detail"].get("action_events", [])
        if bool(event["outcome"]["committed"])
    ]
    audits = [audit(row.get("policy_audit")) for row in learned]
    decisions = sum(len(row["detail"].get("action_events", [])) for row in learned)
    ood_count = sum(int(value.get("ood_count", 0)) for value in audits)
    clipped_decisions = sum(int(value.get("clipped_decisions", 0)) for value in audits)
    prune_summary = _pruning(pruning["rows"])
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
        "pruning_hash_matches": canonical_sha256(pruning["rows"]) == pruning["rows_sha256"],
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
    macro_vs475 = sum(
        float(families[str(family)]["rl_minus_p475"]["scalar_control"]["mean"])
        for family in config["evaluation"]["families"]
    ) / len(config["evaluation"]["families"])
    online_wins = sum(
        float(families[str(family)]["rl_minus_offline"]["scalar_control"]["mean"]) > 0
        for family in config["evaluation"]["families"]
    )
    random_wins = sum(
        float(families[str(family)]["rl_minus_random"]["scalar_control"]["mean"]) > 0
        for family in config["evaluation"]["families"]
    )
    parameter_ratio = _parameter_ratio(rows, "RL48_SAFE", "HEURISTIC_G20_DEV")
    ood_rate = ood_count / max(1, decisions)
    gate = config["gate"]
    checks = {
        "fashion_noninferior_to_p475": float(
            families["fashion_meta"]["rl_minus_p475"]["scalar_control"]["mean"]
        )
        >= float(gate["minimum_fashion_vs_phase475"]),
        "macro_noninferior_to_p475": macro_vs475 >= float(gate["minimum_macro_vs_phase475"]),
        "curriculum_above_offline_domains": online_wins
        >= int(gate["minimum_domains_online_over_offline"]),
        "above_random_domains": random_wins >= int(gate["minimum_domains_over_random"]),
        "parameter_steps_within_margin": float(parameter_ratio["mean"])
        <= float(gate["maximum_parameter_steps_ratio_vs_heuristic"]),
        "kmnist_noninferior_to_no_growth": float(
            families["kmnist_holdout"]["rl_minus_no_growth"]["scalar_control"]["mean"]
        )
        >= float(gate["kmnist_no_growth_noninferiority"]),
        "dormant_prune_rate": float(prune_summary["dormant_prune_rate"])
        >= float(gate["minimum_dormant_prune_rate"]),
        "active_false_positive_rate": float(prune_summary["active_false_positive_rate"])
        <= float(gate["maximum_active_false_positive_rate"]),
        "accepted_prune_damage": float(prune_summary["maximum_accepted_damage"])
        <= float(gate["maximum_accepted_prune_damage"]),
        "policy_ood_rate": ood_rate <= float(gate["maximum_policy_ood_rate"]),
    }
    if not integrity_passed:
        verdict = "INVALID"
    elif all(checks.values()):
        verdict = "P4_8_PASSED"
    elif any(checks.values()):
        verdict = "PARTIAL_POSITIVE"
    else:
        verdict = "NEGATIVE_VALID"
    result: dict[str, Any] = {
        "schema_version": "4.8.0",
        "campaign": str(campaign),
        "integrity": {**integrity, "passed": integrity_passed},
        "families": families,
        "actions": {
            "rl48": _actions(learned),
            "random48": _actions(random_rows),
        },
        "policy_support": {
            "decisions": decisions,
            "ood_count": ood_count,
            "ood_rate": ood_rate,
            "clipped_decisions": clipped_decisions,
            "clipped_rate": clipped_decisions / max(1, decisions),
        },
        "pruning": prune_summary,
        "cross_domain": {
            "macro_scalar_vs_p475": macro_vs475,
            "domains_online_over_offline": online_wins,
            "domains_above_random": random_wins,
            "parameter_steps_ratio_vs_heuristic": parameter_ratio,
        },
        "scientific_checks": checks,
        "gate": verdict,
    }
    result["analysis_sha256"] = canonical_sha256(result)
    output = campaign / "analysis"
    write_json(output / "aggregate.json", result)
    _plot(result, output / "phase48_effects.png")
    (output / "SCIENTIFIC_REPORT.md").write_text(_report(result), encoding="utf-8")
    return result


def audit(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _plot(result: dict[str, Any], path: Path) -> None:
    families = list(result["families"])
    comparisons = (
        ("rl_minus_offline", "RL curricular vs offline"),
        ("rl_minus_p475", "RL 4.8 vs 4.75"),
        ("rl_minus_random", "RL 4.8 vs random"),
        ("rl_minus_static", "RL 4.8 vs estática"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    for axis, (key, title) in zip(axes.flat, comparisons, strict=True):
        means = [
            float(result["families"][family][key]["scalar_control"]["mean"]) for family in families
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
    figure.suptitle("Phase 4.8 — RL curricular seguro")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _report(result: dict[str, Any]) -> str:
    failed = [key for key, value in result["scientific_checks"].items() if not value]
    fashion = result["families"]["fashion_meta"]["rl_minus_p475"]["scalar_control"]
    kmnist = result["families"]["kmnist_holdout"]["rl_minus_no_growth"]["scalar_control"]
    return f"""# Informe científico — Phase 4.8

## Veredicto

**{result["gate"]}**. Integridad: {"válida" if result["integrity"]["passed"] else "inválida"}.

Fashion RL−4.75: {fashion["mean"]:+.6f}; macro RL−4.75:
{result["cross_domain"]["macro_scalar_vs_p475"]:+.6f}. El currículo superó al FQI offline en
{result["cross_domain"]["domains_online_over_offline"]} de 6 familias y a random en
{result["cross_domain"]["domains_above_random"]} de 6.

KMNIST cero-shot RL−no-growth: {kmnist["mean"]:+.6f}. Razón parámetros-paso/heurística:
{result["cross_domain"]["parameter_steps_ratio_vs_heuristic"]["mean"]:.4f}. OOD:
{result["policy_support"]["ood_rate"]:.2%}; clipping auditado:
{result["policy_support"]["clipped_rate"]:.2%}.

Poda dormante: {result["pruning"]["dormant_prune_rate"]:.2%}; falsa poda activa:
{result["pruning"]["active_false_positive_rate"]:.2%}.

Checks fallidos: {", ".join(failed) if failed else "ninguno"}.

No se usaron tests oficiales ni splits llamados validation. Política congelada en evaluación.
"""
