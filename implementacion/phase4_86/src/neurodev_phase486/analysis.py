"""Análisis confirmatorio de Phase 4.86."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from neurodev_phase46.io import canonical_sha256, read_json, read_jsonl, write_json
from neurodev_phase47.analysis import _actions, _condition, _paired, _parameter_ratio, _pruning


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
            "main_minus_p475": _paired(selected, "PORTFOLIO86_G20", "P475_G20"),
            "main_minus_p485": _paired(selected, "PORTFOLIO86_G20", "P485_FINAL_G20"),
            "main_minus_offline": _paired(selected, "PORTFOLIO86_G20", "P485_OFFLINE_G20"),
            "main_minus_rl48": _paired(selected, "PORTFOLIO86_G20", "RL48_G20"),
            "main_minus_neutral": _paired(selected, "PORTFOLIO86_G20", "PORTFOLIO86_NEUTRAL"),
            "neutral_minus_p475": _paired(selected, "PORTFOLIO86_NEUTRAL", "P475_NEUTRAL"),
            "main_minus_heuristic": _paired(selected, "PORTFOLIO86_G20", "HEURISTIC_G20_DEV"),
            "main_minus_no_growth": _paired(selected, "PORTFOLIO86_G20", "NO_GROWTH_G20_LEARN"),
            "main_minus_static": _paired(selected, "PORTFOLIO86_G20", "STATIC86_MATCHED"),
            "selective_minus_p485": _paired(selected, "SELECTIVE86_G20", "P485_FINAL_G20"),
            "selective_minus_p475": _paired(selected, "SELECTIVE86_G20", "P475_G20"),
        }
    learned = [row for row in rows if row["condition"] == "PORTFOLIO86_G20"]
    structural = [
        row
        for row in rows
        if row["condition"] in {"PORTFOLIO86_G20", "SELECTIVE86_G20", "P485_FINAL_G20", "P475_G20"}
    ]
    deltas = [
        float(event["outcome"]["function_delta"])
        for row in structural
        for event in row["detail"].get("action_events", [])
        if bool(event["outcome"]["committed"])
    ]
    audits = [_audit(row.get("policy_audit")) for row in learned]
    decisions = sum(len(row["detail"].get("action_events", [])) for row in learned)
    ood_count = sum(int(value.get("ood_count", 0)) for value in audits)
    clipped = sum(int(value.get("clipped_decisions", 0)) for value in audits)
    routes: dict[str, dict[str, int]] = {}
    for row in learned:
        family = str(row["family"])
        route = _audit(_audit(row.get("policy_audit")).get("route"))
        candidate = str(route.get("candidate", "UNKNOWN"))
        routes.setdefault(family, {})[candidate] = (
            routes.setdefault(family, {}).get(candidate, 0) + 1
        )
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
    family_names = [str(value) for value in config["evaluation"]["families"]]
    macro_p475 = _macro(families, family_names, "main_minus_p475")
    macro_p485 = _macro(families, family_names, "main_minus_p485")
    p475_wins = _wins(families, family_names, "main_minus_p475")
    genome_wins = _wins(families, family_names, "main_minus_neutral")
    selective_wins = _wins(families, family_names, "selective_minus_p485")
    parameter_ratio = _parameter_ratio(rows, "PORTFOLIO86_G20", "HEURISTIC_G20_DEV")
    ood_rate = ood_count / max(1, decisions)
    gate = config["gate"]
    checks = {
        "macro_noninferior_to_p475_g20": macro_p475 >= float(gate["minimum_macro_vs_p475_g20"]),
        "domains_above_p475_g20": p475_wins >= int(gate["minimum_domains_vs_p475_g20"]),
        "macro_noninferior_to_p485_g20": macro_p485
        >= float(gate["minimum_macro_vs_p485_final_g20"]),
        "fashion_noninferior_to_p475_g20": float(
            families["fashion_meta"]["main_minus_p475"]["scalar_control"]["mean"]
        )
        >= float(gate["minimum_fashion_vs_p475_g20"]),
        "text_noninferior_to_p475_g20": float(
            families["text20"]["main_minus_p475"]["scalar_control"]["mean"]
        )
        >= float(gate["minimum_text_vs_p475_g20"]),
        "genome_synergy_domains": genome_wins >= int(gate["minimum_domains_genome_synergy"]),
        "parameter_steps_within_heuristic": float(parameter_ratio["mean"])
        <= float(gate["maximum_parameter_steps_ratio_vs_heuristic"]),
        "kmnist_noninferior_to_no_growth": float(
            families["kmnist_holdout"]["main_minus_no_growth"]["scalar_control"]["mean"]
        )
        >= float(gate["kmnist_no_growth_noninferiority"]),
        "mnist_noninferior_to_no_growth": float(
            families["mnist_holdout"]["main_minus_no_growth"]["scalar_control"]["mean"]
        )
        >= float(gate["mnist_no_growth_noninferiority"]),
        "selective_above_p485_domains": selective_wins
        >= int(gate["minimum_selective_domains_vs_p485"]),
        "dormant_prune_rate": float(prune_summary["dormant_prune_rate"])
        >= float(gate["minimum_dormant_prune_rate"]),
        "active_false_positive_rate": float(prune_summary["active_false_positive_rate"])
        <= float(gate["maximum_active_false_positive_rate"]),
        "accepted_prune_damage": float(prune_summary["maximum_accepted_damage"])
        <= float(gate["maximum_accepted_prune_damage"]),
        "policy_ood_rate": ood_rate <= float(gate["maximum_policy_ood_rate"]),
    }
    primary = [key for key in checks if key != "selective_above_p485_domains"]
    if not integrity_passed:
        verdict = "INVALID"
    elif all(checks[key] for key in primary):
        verdict = (
            "P4_86_PASSED" if checks["selective_above_p485_domains"] else "P4_86_PORTFOLIO_PASSED"
        )
    elif any(checks.values()):
        verdict = "PARTIAL_POSITIVE"
    else:
        verdict = "NEGATIVE_VALID"
    result: dict[str, Any] = {
        "schema_version": "4.86.0",
        "campaign": str(campaign),
        "integrity": {**integrity, "passed": integrity_passed},
        "families": families,
        "actions": {
            "portfolio86": _actions(learned),
            "selective86": _actions([row for row in rows if row["condition"] == "SELECTIVE86_G20"]),
        },
        "routes": routes,
        "policy_support": {
            "decisions": decisions,
            "ood_count": ood_count,
            "ood_rate": ood_rate,
            "clipped_decisions": clipped,
            "clipped_rate": clipped / max(1, decisions),
        },
        "pruning": prune_summary,
        "cross_domain": {
            "macro_scalar_vs_p475_g20": macro_p475,
            "macro_scalar_vs_p485_final_g20": macro_p485,
            "domains_above_p475_g20": p475_wins,
            "domains_genome_synergy": genome_wins,
            "selective_domains_above_p485": selective_wins,
            "parameter_steps_ratio_vs_heuristic": parameter_ratio,
        },
        "scientific_checks": checks,
        "gate": verdict,
    }
    result["analysis_sha256"] = canonical_sha256(result)
    output = campaign / "analysis"
    write_json(output / "aggregate.json", result)
    _plot(result, output / "phase486_effects.png")
    (output / "SCIENTIFIC_REPORT.md").write_text(_report(result), encoding="utf-8")
    return result


def _audit(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _macro(families: dict[str, Any], names: list[str], key: str) -> float:
    return sum(float(families[name][key]["scalar_control"]["mean"]) for name in names) / len(names)


def _wins(families: dict[str, Any], names: list[str], key: str) -> int:
    return sum(float(families[name][key]["scalar_control"]["mean"]) > 0.0 for name in names)


def _plot(result: dict[str, Any], path: Path) -> None:
    families = list(result["families"])
    comparisons = (
        ("main_minus_p475", "portfolio 4.86 vs 4.75"),
        ("main_minus_p485", "portfolio 4.86 vs 4.85"),
        ("main_minus_neutral", "sinergia genoma G20"),
        ("selective_minus_p485", "replay selectivo vs 4.85"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    for axis, (key, title) in zip(axes.flat, comparisons, strict=True):
        means = [
            float(result["families"][family][key]["scalar_control"]["mean"]) for family in families
        ]
        axis.bar(families, means, color=["#2a9d8f" if value > 0 else "#e76f51" for value in means])
        axis.axhline(0, color="black", linewidth=1)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
    figure.supylabel("Δ fitness escalar pareado")
    figure.suptitle("Phase 4.86 — genoma de control y transferencia selectiva")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _report(result: dict[str, Any]) -> str:
    failed = [key for key, value in result["scientific_checks"].items() if not value]
    cross = result["cross_domain"]
    return f"""# Informe científico — Phase 4.86

## Veredicto

**{result["gate"]}**. Integridad: {"válida" if result["integrity"]["passed"] else "inválida"}.

Portfolio−4.75 macro: {cross["macro_scalar_vs_p475_g20"]:+.6f}; portfolio−4.85 macro:
{cross["macro_scalar_vs_p485_final_g20"]:+.6f}. El portfolio superó 4.75 en
{cross["domains_above_p475_g20"]} de 7 familias. El genoma G20 superó al neutral en
{cross["domains_genome_synergy"]} de 7. Replay selectivo superó 4.85 en
{cross["selective_domains_above_p485"]} de 7.

Razón parámetros-paso/heurística: {cross["parameter_steps_ratio_vs_heuristic"]["mean"]:.4f}.
OOD: {result["policy_support"]["ood_rate"]:.2%}; clipping:
{result["policy_support"]["clipped_rate"]:.2%}.
Poda dormante: {result["pruning"]["dormant_prune_rate"]:.2%}; falsa poda activa:
{result["pruning"]["active_false_positive_rate"]:.2%}.

Rutas congeladas observadas: {result["routes"]}.

Checks fallidos: {", ".join(failed) if failed else "ninguno"}.

No se usaron tests oficiales ni splits llamados validation. El controlador permaneció congelado.
"""
