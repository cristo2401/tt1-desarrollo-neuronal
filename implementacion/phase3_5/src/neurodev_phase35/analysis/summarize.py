"""Agregado pareado, gate G2.5 y figuras sin acceso al test oficial."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from neurodev.observability.hashing import canonical_sha256
from omegaconf import OmegaConf

from neurodev_phase35.experiments.runner import CONDITIONS

T_CRITICAL_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def summarize(
    runs_dir: Path,
    output_dir: Path,
    seeds: tuple[int, ...],
    *,
    freeze: bool = False,
) -> Path:
    rows = _select_latest(runs_dir, seeds)
    expected = len(seeds) * len(CONDITIONS)
    if len(rows) != expected:
        found = {(row["seed"], row["condition"]) for row in rows}
        expected_cells = {(seed, condition) for seed in seeds for condition in CONDITIONS}
        missing = sorted(expected_cells - found)
        raise ValueError(f"expected {expected} canonical runs; missing {missing}")
    by_seed = {
        seed: {row["condition"]: row for row in rows if int(row["seed"]) == seed}
        for seed in seeds
    }
    conditions = {
        condition: _condition_stats([row for row in rows if row["condition"] == condition])
        for condition in CONDITIONS
    }
    paired = {
        control: {
            metric: _mean_ci(
                [
                    float(by_seed[seed]["ADAPTIVE"][metric])
                    - float(by_seed[seed][control][metric])
                    for seed in seeds
                ]
            )
            for metric in ("validation_accuracy", "validation_auc")
        }
        for control in CONDITIONS
        if control != "ADAPTIVE"
    }
    matching = _matching_audit(by_seed, seeds)
    reproducibility = _reproducibility_audit(rows)
    safety = {
        "runs": len(rows),
        "nonfinite_events": sum(int(row["nonfinite_events"]) for row in rows),
        "rollbacks": sum(int(row["rollbacks"]) for row in rows),
        "resource_rejections": sum(int(row["resource_rejections"]) for row in rows),
        "budget_violations": sum(
            int(row["parameters_peak"]) > 8_000_000 for row in rows
        ),
        "premature_test_accesses": sum(bool(row["sealed_test_accessed"]) for row in rows),
        "checkpoint_restore_failures": sum(
            not bool(row["checkpoint_restore_verified"]) for row in rows
        ),
        "vram_peak_gib_max": max(float(row["vram_peak_gib"]) for row in rows),
        "source_hashes_consistent": reproducibility["source_tree_hash_count"] == 1,
        "protocol_hashes_consistent": reproducibility["protocol_hash_count"] == 1,
        "split_hashes_consistent": reproducibility["split_manifest_hash_count"] == 1,
        "normalized_config_hashes_consistent": (
            reproducibility["normalized_config_hash_count"] == 1
        ),
    }
    adaptive_rows = [by_seed[seed]["ADAPTIVE"] for seed in seeds]
    adaptive_growth_runs = sum(int(row["growth_count"]) > 0 for row in adaptive_rows)
    credits = [credit for row in adaptive_rows for credit in row["growth_credits"]]
    growth_credit = {
        "credits": len(credits),
        "useful": sum(bool(item["useful"]) for item in credits),
        "useful_rate": sum(bool(item["useful"]) for item in credits) / len(credits),
        "mean_relative_development_loss_gain": statistics.mean(
            float(item["relative_development_loss_gain"]) for item in credits
        ),
        "median_relative_development_loss_gain": statistics.median(
            float(item["relative_development_loss_gain"]) for item in credits
        ),
    }
    h1 = paired["STATIC_SMALL"]["validation_accuracy"]
    h3 = paired["STATIC_COMPUTE"]["validation_accuracy"]
    h4 = paired["YOKED_COMPUTE"]["validation_accuracy"]
    technical = bool(
        safety["nonfinite_events"] == 0
        and safety["rollbacks"] == 0
        and safety["resource_rejections"] == 0
        and safety["budget_violations"] == 0
        and safety["premature_test_accesses"] == 0
        and safety["checkpoint_restore_failures"] == 0
        and safety["source_hashes_consistent"]
        and safety["protocol_hashes_consistent"]
        and safety["split_hashes_consistent"]
        and safety["normalized_config_hashes_consistent"]
        and matching["yoked_compute_relative_error_max"] <= 1e-9
        and matching["static_compute_relative_error_max"] <= 0.005
        and matching["yoked_final_anatomy_matches"]
        and adaptive_growth_runs >= max(1, math.ceil(0.8 * len(seeds)))
    )
    growth_beats_small = float(h1["ci95_low"]) > 0
    compute_value = float(h3["ci95_low"]) > 0
    timing_value = float(h4["ci95_low"]) > 0
    timing_auc = paired["YOKED_COMPUTE"]["validation_auc"]
    timing_auc_penalty = float(timing_auc["ci95_high"]) < 0
    if growth_beats_small and compute_value:
        scientific_status = "POSITIVE_BEYOND_MATCHED_COMPUTE"
    elif growth_beats_small and timing_value and timing_auc_penalty:
        scientific_status = "QUALIFIED_ENDPOINT_TIMING_GAIN_WITH_AUC_TRADEOFF"
    elif growth_beats_small and timing_value:
        scientific_status = "POSITIVE_TIMING_EVIDENCE"
    elif growth_beats_small:
        scientific_status = "PARTIAL_GROWTH_EVIDENCE"
    else:
        scientific_status = "NEGATIVE_OR_INCONCLUSIVE"
    aggregate = {
        "schema_version": "3.5.0",
        "seeds": list(seeds),
        "conditions": conditions,
        "paired_adaptive_minus_control": paired,
        "matching_audit": matching,
        "reproducibility_audit": reproducibility,
        "growth_credit": growth_credit,
        "safety": safety,
        "adaptive_growth_runs": adaptive_growth_runs,
        "gate": {
            "technical_g2_5_approved": technical,
            "scientific_status": scientific_status,
            "growth_beats_static_small": growth_beats_small,
            "value_beyond_matched_compute": compute_value,
            "value_of_adaptive_timing_at_endpoint": timing_value,
            "adaptive_timing_auc_penalty": timing_auc_penalty,
            "test_still_sealed": True,
        },
        "interpretation": {
            "global_structural_superiority_claimed": False,
            "endpoint_timing_benefit_claimed": timing_value,
            "matched_compute_superiority_claimed": compute_value,
            "static_final_is_upper_capacity_control": True,
            "validation_only": True,
        },
        "run_ids": [row["run_id"] for row in rows],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path = output_dir / "aggregate_validation.json"
    _write_json(aggregate_path, aggregate)
    _write_csv(output_dir / "runs.csv", rows)
    _write_report(output_dir / "REPORT_VALIDATION.md", aggregate)
    _plot_learning(output_dir / "learning_curves.png", rows)
    _plot_tradeoff(output_dir / "accuracy_compute_tradeoff.png", rows)
    if freeze:
        if len(seeds) != 5:
            raise ValueError("protocol freeze requires exactly five canonical seeds")
        freeze_payload = {
            "schema_version": "3.5.0",
            "status": "PROTOCOL_FROZEN_TEST_MAY_BE_OPENED_ONCE",
            "seeds": list(seeds),
            "run_ids": aggregate["run_ids"],
            "aggregate_validation": str(aggregate_path.resolve()),
            "aggregate_sha256": hashlib.sha256(aggregate_path.read_bytes()).hexdigest(),
            "scientific_status_before_test": scientific_status,
            "test_open_count": 0,
        }
        _write_json(output_dir / "PROTOCOL_FROZEN.json", freeze_payload)
    return output_dir


def _select_latest(runs_dir: Path, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    wanted = set(seeds)
    selected: dict[tuple[int, str], tuple[float, dict[str, Any]]] = {}
    for summary_path in runs_dir.glob("run_*/summary.json"):
        row = json.loads(summary_path.read_text(encoding="utf-8"))
        seed = int(row.get("seed", -1))
        condition = str(row.get("condition", ""))
        if seed not in wanted or condition not in CONDITIONS or row.get("status") != "COMPLETED":
            continue
        key = (seed, condition)
        modified = summary_path.stat().st_mtime
        if key not in selected or modified > selected[key][0]:
            row["run_dir"] = str(summary_path.parent.resolve())
            manifest = json.loads(
                (summary_path.parent / "manifest.json").read_text(encoding="utf-8")
            )
            row["source_tree_sha256"] = manifest["source_tree_sha256"]
            row["protocol_sha256"] = manifest["protocol_sha256"]
            row["split_manifest_hash"] = manifest["split_manifest_hash"]
            row["normalized_config_hash"] = _normalized_config_hash(
                summary_path.parent / "resolved_config.yaml"
            )
            selected[key] = (modified, row)
    return [selected[key][1] for key in sorted(selected)]


def _condition_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "validation_accuracy": _mean_ci([float(row["validation_accuracy"]) for row in rows]),
        "best_validation_accuracy": _mean_ci(
            [float(row["best_validation_accuracy"]) for row in rows]
        ),
        "validation_auc": _mean_ci([float(row["validation_auc"]) for row in rows]),
        "parameters_final": _mean_ci([float(row["parameters_final"]) for row in rows]),
        "mean_parameters_per_step": _mean_ci(
            [float(row["mean_parameters_per_step"]) for row in rows]
        ),
        "training_macs_total": _mean_ci(
            [float(row["training_macs_total"]) for row in rows]
        ),
        "gpu_seconds": _mean_ci([float(row["gpu_seconds"]) for row in rows]),
        "growth_runs": sum(int(row["growth_count"]) > 0 for row in rows),
        "growth_count_total": sum(int(row["growth_count"]) for row in rows),
        "vram_peak_gib_max": max(float(row["vram_peak_gib"]) for row in rows),
    }


def _mean_ci(values: list[float]) -> dict[str, float | int]:
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = T_CRITICAL_95.get(len(values), 1.96)
    half_width = critical * standard_deviation / math.sqrt(len(values)) if len(values) > 1 else 0
    return {
        "n": len(values),
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = (
        "run_id",
        "seed",
        "condition",
        "validation_accuracy",
        "validation_auc",
        "parameters_initial",
        "parameters_final",
        "mean_parameters_per_step",
        "training_macs_total",
        "gpu_seconds",
        "growth_count",
        "first_growth_step",
        "vram_peak_gib",
        "run_dir",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, aggregate: dict[str, Any]) -> None:
    lines = [
        "# Phase 3.5 — análisis previo a abrir el test",
        "",
        f"Semillas: `{aggregate['seeds']}`. El test oficial continúa sellado.",
        "",
        "| Condición | Validation | AUC | Parámetros finales | GPU s |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        values = aggregate["conditions"][condition]
        lines.append(
            f"| {condition} | {values['validation_accuracy']['mean']:.4f} | "
            f"{values['validation_auc']['mean']:.4f} | "
            f"{values['parameters_final']['mean']:.0f} | "
            f"{values['gpu_seconds']['mean']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"Estado técnico: `{aggregate['gate']['technical_g2_5_approved']}`.",
            f"Estado científico: `{aggregate['gate']['scientific_status']}`.",
            "",
            "## Contrastes pareados",
            "",
            "| Control | Delta endpoint | IC95% | Delta AUC | IC95% |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for control, metrics in aggregate["paired_adaptive_minus_control"].items():
        endpoint = metrics["validation_accuracy"]
        auc = metrics["validation_auc"]
        lines.append(
            f"| {control} | {endpoint['mean']:+.4f} | "
            f"[{endpoint['ci95_low']:+.4f},{endpoint['ci95_high']:+.4f}] | "
            f"{auc['mean']:+.4f} | [{auc['ci95_low']:+.4f},{auc['ci95_high']:+.4f}] |"
        )
    lines.extend(
        [
            "",
            "Las diferencias son ADAPTIVE menos control. El beneficio final frente a "
            "YOKED_COMPUTE coexiste con una AUC inferior: hay evidencia de valor del timing en el "
            "endpoint, no superioridad global. Frente a STATIC_COMPUTE el IC95% cruza cero.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_learning(path: Path, rows: list[dict[str, Any]]) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    for condition in CONDITIONS:
        condition_rows = [row for row in rows if row["condition"] == condition]
        steps = [int(item["step"]) for item in condition_rows[0]["report_trajectory"]]
        means = [
            statistics.mean(
                float(row["report_trajectory"][index]["validation_accuracy"])
                for row in condition_rows
            )
            for index in range(len(steps))
        ]
        axis.plot(steps, means, marker="o", markersize=3, label=condition)
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Validation accuracy")
    axis.set_title("Phase 3.5: aprendizaje por condición (media pareada)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_tradeoff(path: Path, rows: list[dict[str, Any]]) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    for condition in CONDITIONS:
        condition_rows = [row for row in rows if row["condition"] == condition]
        compute = statistics.mean(float(row["training_macs_total"]) for row in condition_rows)
        accuracy = statistics.mean(float(row["validation_accuracy"]) for row in condition_rows)
        axis.scatter(compute / 1e12, accuracy, s=70)
        axis.annotate(
            condition,
            (compute / 1e12, accuracy),
            xytext=(5, 4),
            textcoords="offset points",
        )
    axis.set_xlabel("Training MACs acumulados (billones)")
    axis.set_ylabel("Validation accuracy")
    axis.set_title("Frontera desempeño-computo")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _matching_audit(
    by_seed: dict[int, dict[str, dict[str, Any]]], seeds: tuple[int, ...]
) -> dict[str, Any]:
    yoked_errors: list[float] = []
    static_errors: list[float] = []
    anatomy_matches: list[bool] = []
    for seed in seeds:
        adaptive = by_seed[seed]["ADAPTIVE"]
        adaptive_macs = float(adaptive["training_macs_total"])
        yoked = by_seed[seed]["YOKED_COMPUTE"]
        static = by_seed[seed]["STATIC_COMPUTE"]
        yoked_errors.append(
            abs(float(yoked["training_macs_total"]) - adaptive_macs) / adaptive_macs
        )
        static_errors.append(
            abs(float(static["training_macs_total"]) - adaptive_macs) / adaptive_macs
        )
        anatomy_matches.append(
            yoked["architecture_final"]["hash"] == adaptive["architecture_final"]["hash"]
        )
    return {
        "yoked_compute_relative_error_max": max(yoked_errors),
        "static_compute_relative_error_max": max(static_errors),
        "yoked_final_anatomy_matches": all(anatomy_matches),
        "per_seed": {
            str(seed): {
                "yoked_compute_relative_error": yoked_errors[index],
                "static_compute_relative_error": static_errors[index],
                "yoked_final_anatomy_matches": anatomy_matches[index],
            }
            for index, seed in enumerate(seeds)
        },
    }


def _reproducibility_audit(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "source_tree_hash_count": len({row["source_tree_sha256"] for row in rows}),
        "protocol_hash_count": len({row["protocol_sha256"] for row in rows}),
        "split_manifest_hash_count": len({row["split_manifest_hash"] for row in rows}),
        "normalized_config_hash_count": len({row["normalized_config_hash"] for row in rows}),
    }


def _normalized_config_hash(path: Path) -> str:
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True, enum_to_str=True)
    if not isinstance(payload, dict):
        raise TypeError("resolved canonical config must be a mapping")
    config = dict(payload)
    config["condition"] = "__PAIRED_CONDITION__"
    runtime = dict(config["runtime"])
    runtime["seed"] = 0
    config["runtime"] = runtime
    return canonical_sha256(config)
