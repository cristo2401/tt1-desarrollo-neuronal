"""Análisis confirmatorio preregistrado de Phase 4.75."""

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
            "p475_minus_p47": _paired(selected, "LEARNED475_SAFE", "LEARNED47_SAFE"),
            "p475_minus_no_prune": _paired(selected, "LEARNED475_SAFE", "LEARNED475_NO_PRUNE"),
            "p475_minus_heuristic": _paired(selected, "LEARNED475_SAFE", "HEURISTIC_G20_DEV"),
            "p475_minus_no_growth": _paired(selected, "LEARNED475_SAFE", "NO_GROWTH"),
            "p475_minus_random": _paired(selected, "LEARNED475_SAFE", "RANDOM475_SAFE"),
            "p475_minus_static": _paired(selected, "LEARNED475_SAFE", "STATIC475_MATCHED"),
        }
    learned = [row for row in rows if row["condition"] == "LEARNED475_SAFE"]
    random_rows = [row for row in rows if row["condition"] == "RANDOM475_SAFE"]
    structural = [
        row
        for row in rows
        if row["condition"]
        in {"LEARNED475_SAFE", "LEARNED475_NO_PRUNE", "RANDOM475_SAFE", "LEARNED47_SAFE"}
    ]
    deltas = [
        float(event["outcome"]["function_delta"])
        for row in structural
        for event in row["detail"].get("action_events", [])
        if bool(event["outcome"]["committed"])
    ]
    prune_summary = _pruning(pruning["rows"])
    audits = [cast_audit(row.get("policy_audit")) for row in learned]
    decisions = sum(len(row["detail"].get("action_events", [])) for row in learned)
    ood_count = sum(int(audit.get("ood_count", 0)) for audit in audits)
    clipped_count = sum(int(audit.get("clipped_count", 0)) for audit in audits)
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
    random_wins = sum(
        float(families[str(family)]["p475_minus_random"]["scalar_control"]["mean"]) > 0
        for family in config["evaluation"]["families"]
    )
    macro_vs47 = sum(
        float(families[str(family)]["p475_minus_p47"]["scalar_control"]["mean"])
        for family in config["evaluation"]["families"]
    ) / len(config["evaluation"]["families"])
    parameter_ratio = _parameter_ratio(rows, "LEARNED475_SAFE", "HEURISTIC_G20_DEV")
    ood_rate = ood_count / max(1, decisions)
    gate = config["gate"]
    checks = {
        "fashion_noninferior_to_p47": float(
            families["fashion_meta"]["p475_minus_p47"]["scalar_control"]["mean"]
        )
        >= float(gate["minimum_fashion_vs_phase47"]),
        "macro_noninferior_to_p47": macro_vs47 >= float(gate["minimum_macro_vs_phase47"]),
        "above_random_domains": random_wins >= int(gate["minimum_domains_over_random"]),
        "parameter_steps_within_margin": float(parameter_ratio["mean"])
        <= float(gate["maximum_parameter_steps_ratio_vs_heuristic"]),
        "fashion_static_win_fraction": float(
            families["fashion_meta"]["p475_minus_static"]["scalar_control"]["positive_fraction"]
        )
        >= float(gate["minimum_fashion_static_win_fraction"]),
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
        verdict = "P4_75_PASSED"
    elif any(checks.values()):
        verdict = "PARTIAL_POSITIVE"
    else:
        verdict = "NEGATIVE_VALID"
    result: dict[str, Any] = {
        "schema_version": "4.75.0",
        "campaign": str(campaign),
        "integrity": {**integrity, "passed": integrity_passed},
        "families": families,
        "actions": {
            "learned475": _actions(learned),
            "random475": _actions(random_rows),
        },
        "policy_support": {
            "decisions": decisions,
            "ood_count": ood_count,
            "ood_rate": ood_rate,
            "clipped_count": clipped_count,
        },
        "pruning": prune_summary,
        "cross_domain": {
            "domains_above_random": random_wins,
            "macro_scalar_vs_p47": macro_vs47,
            "parameter_steps_ratio_vs_heuristic": parameter_ratio,
        },
        "scientific_checks": checks,
        "gate": verdict,
    }
    result["analysis_sha256"] = canonical_sha256(result)
    output = campaign / "analysis"
    write_json(output / "aggregate.json", result)
    _plot(result, output / "phase475_effects.png")
    (output / "SCIENTIFIC_REPORT.md").write_text(_report(result), encoding="utf-8")
    return result


def cast_audit(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _plot(result: dict[str, Any], path: Path) -> None:
    families = list(result["families"])
    comparisons = (
        ("p475_minus_p47", "4.75 vs 4.7"),
        ("p475_minus_heuristic", "4.75 vs heurística"),
        ("p475_minus_random", "4.75 vs random"),
        ("p475_minus_static", "4.75 vs estática"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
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
    figure.suptitle("Phase 4.75 — cierre de poda y coste")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _report(result: dict[str, Any]) -> str:
    failed = [key for key, value in result["scientific_checks"].items() if not value]
    fashion = result["families"]["fashion_meta"]["p475_minus_p47"]["scalar_control"]
    return f"""# Informe científico — Phase 4.75

## Veredicto

**{result["gate"]}**. Integridad: {"válida" if result["integrity"]["passed"] else "inválida"}.

Fashion 4.75−4.7: {fashion["mean"]:+.6f} (IC95% {fashion["ci95_bootstrap"][0]:+.6f},
{fashion["ci95_bootstrap"][1]:+.6f}). Media macro frente a 4.7:
{result["cross_domain"]["macro_scalar_vs_p47"]:+.6f}. Razón de parámetros-paso frente a heurística:
{result["cross_domain"]["parameter_steps_ratio_vs_heuristic"]["mean"]:.4f}.

Poda dormante: {result["pruning"]["dormant_prune_rate"]:.2%}; falsa poda activa:
{result["pruning"]["active_false_positive_rate"]:.2%};
OOD: {result["policy_support"]["ood_rate"]:.2%}.

Checks fallidos: {", ".join(failed) if failed else "ninguno"}.

No se usaron tests oficiales ni splits llamados validation. El controlador permaneció congelado.
"""
