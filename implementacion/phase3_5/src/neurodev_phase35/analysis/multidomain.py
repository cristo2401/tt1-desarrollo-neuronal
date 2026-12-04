"""Agregación pareada y freeze pretest de la campaña multidominio."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np

from neurodev_phase35.experiments.runner import CONDITIONS

SCENARIOS = ("text20", "har", "k49lt", "cifar100", "cartpole", "acrobot")


def analyze_registry(
    registry_path: Path,
    output_dir: Path,
    *,
    freeze: bool = False,
) -> Path:
    registry = cast(dict[str, Any], json.loads(registry_path.read_text(encoding="utf-8")))
    entries = cast(dict[str, Any], registry["runs"])
    seeds = tuple(int(item) for item in registry["canonical_seeds"])
    runs: dict[tuple[str, int, str], dict[str, Any]] = {}
    run_dirs: dict[tuple[str, int, str], Path] = {}
    for scenario in SCENARIOS:
        for seed in seeds:
            for condition in CONDITIONS:
                key = f"{scenario}:{seed}:{condition}"
                if key not in entries:
                    raise ValueError(f"canonical registry is missing {key}")
                entry = cast(dict[str, Any], entries[key])
                run_dir = Path(str(entry["run_dir"]))
                summary_path = run_dir / "summary.json"
                if _sha256(summary_path) != entry["summary_sha256"]:
                    raise ValueError(f"summary hash mismatch for {key}")
                summary = cast(
                    dict[str, Any], json.loads(summary_path.read_text(encoding="utf-8"))
                )
                if summary["status"] != "COMPLETED" or summary["sealed_test_accessed"]:
                    raise ValueError(f"invalid pretest state for {key}")
                runs[(scenario, seed, condition)] = summary
                run_dirs[(scenario, seed, condition)] = run_dir

    conditions: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    statuses: dict[str, str] = {}
    for scenario in SCENARIOS:
        conditions[scenario] = {}
        for condition in CONDITIONS:
            selected = [runs[(scenario, seed, condition)] for seed in seeds]
            conditions[scenario][condition] = {
                "validation_metric": _mean_ci(
                    [float(item["validation_metric"]) for item in selected]
                ),
                "validation_auc": _mean_ci(
                    [float(item["validation_auc"]) for item in selected]
                ),
                "parameters_final": _mean_ci(
                    [float(item["parameters_final"]) for item in selected]
                ),
                "mean_parameters_per_step": _mean_ci(
                    [float(item["mean_parameters_per_step"]) for item in selected]
                ),
                "training_macs_total": _mean_ci(
                    [float(item["training_macs_total"]) for item in selected]
                ),
                "growth_count_total": sum(int(item["growth_count"]) for item in selected),
                "vram_peak_gib_max": max(float(item["vram_peak_gib"]) for item in selected),
            }
        paired[scenario] = {}
        for control in CONDITIONS:
            if control == "ADAPTIVE":
                continue
            paired[scenario][control] = {
                "validation_metric": _mean_ci(
                    [
                        float(runs[(scenario, seed, "ADAPTIVE")]["validation_metric"])
                        - float(runs[(scenario, seed, control)]["validation_metric"])
                        for seed in seeds
                    ]
                ),
                "validation_auc": _mean_ci(
                    [
                        float(runs[(scenario, seed, "ADAPTIVE")]["validation_auc"])
                        - float(runs[(scenario, seed, control)]["validation_auc"])
                        for seed in seeds
                    ]
                ),
                "direction_count": sum(
                    float(runs[(scenario, seed, "ADAPTIVE")]["validation_metric"])
                    > float(runs[(scenario, seed, control)]["validation_metric"])
                    for seed in seeds
                ),
            }
        statuses[scenario] = _scenario_status(conditions[scenario], paired[scenario])

    matching = _matching_audit(runs, seeds)
    safety = _safety_audit(runs)
    reproducibility = _reproducibility_audit(run_dirs)
    cross_domain = _cross_domain_summary(paired)
    aggregate = {
        "schema_version": "3.5.1",
        "status": "VALIDATION_FROZEN_READY" if freeze else "VALIDATION_ANALYZED_TEST_SEALED",
        "seeds": list(seeds),
        "scenarios": list(SCENARIOS),
        "conditions": conditions,
        "paired_adaptive_minus_control": paired,
        "scenario_status": statuses,
        "cross_domain": cross_domain,
        "matching_audit": matching,
        "safety": safety,
        "reproducibility_audit": reproducibility,
        "run_ids": {
            scenario: [
                runs[(scenario, seed, condition)]["run_id"]
                for seed in seeds
                for condition in CONDITIONS
            ]
            for scenario in SCENARIOS
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path = output_dir / "aggregate_validation.json"
    _write_json(aggregate_path, aggregate)
    _write_report(output_dir / "REPORT_VALIDATION.md", aggregate)
    _plot_deltas(output_dir / "paired_endpoint_deltas.png", paired)
    _plot_tradeoff(output_dir / "performance_compute.png", conditions)
    if freeze:
        if seeds != (4101, 4102, 4103, 4104, 4105):
            raise ValueError("freeze requires the five predeclared seeds")
        if not safety["technical_integrity"] or not reproducibility["consistent"]:
            raise ValueError("cannot freeze a technically inconsistent campaign")
        marker = {
            "schema_version": "3.5.1",
            "status": "MULTIDOMAIN_PROTOCOL_FROZEN",
            "registry": str(registry_path.resolve()),
            "registry_sha256": _sha256(registry_path),
            "aggregate_validation": str(aggregate_path.resolve()),
            "aggregate_validation_sha256": _sha256(aggregate_path),
            "protocol": str(
                (registry_path.parents[2] / "docs" / "MULTIDOMAIN_PROTOCOL.md").resolve()
            ),
            "seeds": list(seeds),
            "run_ids": aggregate["run_ids"],
            "test_open_count": {scenario: 0 for scenario in SCENARIOS},
        }
        _write_json(output_dir / "MULTIDOMAIN_FROZEN.json", marker)
    return aggregate_path


def _scenario_status(conditions: dict[str, Any], paired: dict[str, Any]) -> str:
    if int(conditions["ADAPTIVE"]["growth_count_total"]) == 0:
        return "REPRODUCIBLE_ABSTENTION"
    strict = paired["STATIC_COMPUTE"]["validation_metric"]
    timing = paired["YOKED_COMPUTE"]["validation_metric"]
    if float(strict["ci95_low"]) > 0 and float(timing["ci95_low"]) > 0:
        return "POSITIVE_BEYOND_COMPUTE_AND_TIMING"
    if float(timing["ci95_low"]) > 0:
        return "QUALIFIED_TIMING_GAIN"
    if float(strict["ci95_high"]) < 0 or float(timing["ci95_high"]) < 0:
        return "NEGATIVE_TRANSFER"
    return "INCONCLUSIVE"


def _matching_audit(
    runs: dict[tuple[str, int, str], dict[str, Any]], seeds: tuple[int, ...]
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    static_errors: list[float] = []
    yoked_errors: list[float] = []
    anatomy_matches: list[bool] = []
    for scenario in SCENARIOS:
        for seed in seeds:
            adaptive = runs[(scenario, seed, "ADAPTIVE")]
            static = runs[(scenario, seed, "STATIC_COMPUTE")]
            yoked = runs[(scenario, seed, "YOKED_COMPUTE")]
            adaptive_macs = float(adaptive["training_macs_total"])
            static_error = abs(float(static["training_macs_total"]) - adaptive_macs) / adaptive_macs
            yoked_error = abs(float(yoked["training_macs_total"]) - adaptive_macs) / adaptive_macs
            anatomy = yoked["architecture_final"] == adaptive["architecture_final"]
            rows[f"{scenario}:{seed}"] = {
                "static_compute_relative_error": static_error,
                "yoked_compute_relative_error": yoked_error,
                "yoked_final_anatomy_matches": anatomy,
            }
            static_errors.append(static_error)
            yoked_errors.append(yoked_error)
            anatomy_matches.append(anatomy)
    return {
        "per_pair": rows,
        "static_compute_relative_error_max": max(static_errors),
        "yoked_compute_relative_error_max": max(yoked_errors),
        "yoked_final_anatomy_matches": all(anatomy_matches),
    }


def _safety_audit(runs: dict[tuple[str, int, str], dict[str, Any]]) -> dict[str, Any]:
    selected = list(runs.values())
    result = {
        "runs": len(selected),
        "rollbacks": sum(int(item["rollbacks"]) for item in selected),
        "resource_rejections": sum(int(item["resource_rejections"]) for item in selected),
        "nonfinite_events": sum(int(item["nonfinite_events"]) for item in selected),
        "checkpoint_restore_failures": sum(
            not bool(item["checkpoint_restore_verified"]) for item in selected
        ),
        "premature_test_accesses": sum(bool(item["sealed_test_accessed"]) for item in selected),
        "vram_peak_gib_max": max(float(item["vram_peak_gib"]) for item in selected),
    }
    result["technical_integrity"] = not any(
        int(result[key])
        for key in (
            "rollbacks",
            "resource_rejections",
            "nonfinite_events",
            "checkpoint_restore_failures",
            "premature_test_accesses",
        )
    )
    return result


def _reproducibility_audit(
    run_dirs: dict[tuple[str, int, str], Path]
) -> dict[str, Any]:
    manifests = [
        json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        for path in run_dirs.values()
    ]
    source_hashes = {item["source_tree_sha256"] for item in manifests}
    protocol_hashes = {item["protocol_sha256"] for item in manifests}
    return {
        "source_tree_hash_count": len(source_hashes),
        "protocol_hash_count": len(protocol_hashes),
        "consistent": len(source_hashes) == 1 and len(protocol_hashes) == 1,
    }


def _cross_domain_summary(paired: dict[str, Any]) -> dict[str, Any]:
    return {
        control: {
            "positive_mean_scenarios": sum(
                float(paired[scenario][control]["validation_metric"]["mean"]) > 0
                for scenario in SCENARIOS
            ),
            "positive_ci_scenarios": sum(
                float(paired[scenario][control]["validation_metric"]["ci95_low"]) > 0
                for scenario in SCENARIOS
            ),
            "negative_ci_scenarios": sum(
                float(paired[scenario][control]["validation_metric"]["ci95_high"]) < 0
                for scenario in SCENARIOS
            ),
        }
        for control in ("STATIC_SMALL", "STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE")
    }


def _mean_ci(values: list[float]) -> dict[str, float | int]:
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = 2.776 if len(values) == 5 else 1.96
    half_width = critical * deviation / math.sqrt(len(values))
    return {
        "n": len(values),
        "mean": mean,
        "standard_deviation": deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _write_report(path: Path, aggregate: dict[str, Any]) -> None:
    lines = [
        "# Phase 3.5 multidominio — validation pretest",
        "",
        "Cinco semillas pareadas por escenario. Todos los tests permanecen sellados.",
        "",
        "| Escenario | ADAPTIVE | Δ small | Δ static-compute | Δ yoked | Estado |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for scenario in SCENARIOS:
        adaptive = aggregate["conditions"][scenario]["ADAPTIVE"]["validation_metric"]["mean"]
        differences = aggregate["paired_adaptive_minus_control"][scenario]
        lines.append(
            f"| {scenario} | {adaptive:.4f} | "
            f"{differences['STATIC_SMALL']['validation_metric']['mean']:+.4f} | "
            f"{differences['STATIC_COMPUTE']['validation_metric']['mean']:+.4f} | "
            f"{differences['YOKED_COMPUTE']['validation_metric']['mean']:+.4f} | "
            f"{aggregate['scenario_status'][scenario]} |"
        )
    lines.extend(
        [
            "",
            "Las diferencias son ADAPTIVE menos control. Los IC95% y auditorías "
            "completas están en ",
            "`aggregate_validation.json`. Abstención significa que las cinco condiciones son "
            "anatómica y computacionalmente idénticas porque el diagnóstico decidió no crecer.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_deltas(path: Path, paired: dict[str, Any]) -> None:
    controls = ("STATIC_SMALL", "STATIC_COMPUTE", "YOKED_COMPUTE")
    positions = np.arange(len(SCENARIOS))
    width = 0.24
    figure, axis = plt.subplots(figsize=(12, 6))
    for index, control in enumerate(controls):
        values = [
            paired[scenario][control]["validation_metric"]["mean"] for scenario in SCENARIOS
        ]
        axis.bar(positions + (index - 1) * width, values, width, label=control)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticks(positions, SCENARIOS)
    axis.set_ylabel("Delta métrica validation (ADAPTIVE - control)")
    axis.set_title("Transferencia del crecimiento adaptativo entre dominios")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_tradeoff(path: Path, conditions: dict[str, Any]) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, scenario in zip(axes.flat, SCENARIOS, strict=True):
        for condition in CONDITIONS:
            values = conditions[scenario][condition]
            axis.scatter(
                values["training_macs_total"]["mean"] / 1e9,
                values["validation_metric"]["mean"],
                label=condition,
            )
        axis.set_title(scenario)
        axis.set_xlabel("MACs (miles de millones)")
        axis.set_ylabel("métrica")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=5)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
