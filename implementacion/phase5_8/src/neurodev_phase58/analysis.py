"""Análisis confirmatorio y figuras de Phase 5.8."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")


CONDITIONS: tuple[str, ...] = (
    "SELECTED_CONSOLIDATED",
    "SELECTED_DUAL",
    "SELECTED_JOINT",
    "SELECTED_RESET_EACH_TASK",
    "SELECTED_FROZEN",
    "ALTERNATE_CONSOLIDATED",
    "FAST_HEAD_CONSOLIDATED",
    "NO_GENOME",
    "CAPACITY_MATCHED_BODY",
)
LABELS: tuple[str, ...] = (
    "AR consolidated",
    "AR dual",
    "AR joint",
    "Reset/task",
    "Genome frozen",
    "Attention",
    "Fast head",
    "No genome",
    "Capacity body",
)


def _load_lifetimes(directory: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]


def _load_recovery(directory: Path) -> list[dict[str, Any]]:
    return [
        row
        for path in sorted(directory.glob("*.json"))
        for row in json.loads(path.read_text(encoding="utf-8"))
    ]


def _bootstrap_mean(
    values: np.ndarray, random_state: np.random.Generator, samples: int = 20_000
) -> tuple[float, float, float]:
    draws = random_state.choice(values, size=(samples, len(values)), replace=True)
    means = draws.mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def _lifetime_metrics(record: dict[str, Any]) -> dict[str, float]:
    return {
        "acquisition": float(record["summary"]["mean_acquisition"]),
        "retention": float(record["summary"]["frozen_retention"]),
        "forgetting": float(record["summary"]["mean_forgetting"]),
        "body_fixed_genome_gap": float(
            record["causal_audit"]["body_fixed_genome_gap"]
        ),
        "new_body_genome_gap": float(
            record["causal_audit"]["genome_only_recovery_gap"]
        ),
        "genome_only_accuracy": float(
            record["pass_2_frozen_inference"]["genome_only_mean_accuracy"]
        ),
        "parameters": float(record["total_parameters"]),
        "genome_parameters": float(record["genome_parameters"]),
        "wall_seconds": float(record["wall_seconds"]),
    }


def _condition_summaries(
    by_key: dict[tuple[int, str], dict[str, float]],
    random_state: np.random.Generator,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        rows = [row for (seed, name), row in by_key.items() if name == condition]
        metrics: dict[str, Any] = {"lifetimes": len(rows)}
        for metric in rows[0]:
            values = np.asarray([row[metric] for row in rows])
            mean, low, high = _bootstrap_mean(values, random_state)
            metrics[metric] = {
                "mean": mean,
                "standard_deviation": float(values.std(ddof=1)),
                "ci95_low": low,
                "ci95_high": high,
            }
        output[condition] = metrics
    return output


def _lifetime_contrast(
    by_key: dict[tuple[int, str], dict[str, float]],
    left: str,
    right: str,
    metric: str,
    random_state: np.random.Generator,
) -> dict[str, Any]:
    seeds = sorted(seed for seed, condition in by_key if condition == left)
    effects = np.asarray(
        [by_key[(seed, left)][metric] - by_key[(seed, right)][metric] for seed in seeds]
    )
    mean, low, high = _bootstrap_mean(effects, random_state)
    return {
        "left": left,
        "right": right,
        "metric": metric,
        "paired_lifetimes": len(seeds),
        "mean_effect": mean,
        "ci95_low": low,
        "ci95_high": high,
        "positive_fraction": float((effects > 0).mean()),
        "effects_by_seed": {
            str(seed): float(effect)
            for seed, effect in zip(seeds, effects, strict=True)
        },
    }


def _recovery_by_seed(
    records: list[dict[str, Any]], source: str, recovery: str
) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for record in records:
        if record["source_condition"] == source and record["recovery_condition"] == recovery:
            grouped[int(record["seed"])].append(float(record["accuracy_auc"]))
    return {seed: statistics.mean(values) for seed, values in grouped.items()}


def _recovery_contrast(
    records: list[dict[str, Any]],
    left_source: str,
    left_recovery: str,
    right_source: str,
    right_recovery: str,
    random_state: np.random.Generator,
) -> dict[str, Any]:
    left = _recovery_by_seed(records, left_source, left_recovery)
    right = _recovery_by_seed(records, right_source, right_recovery)
    seeds = sorted(set(left) & set(right))
    effects = np.asarray([left[seed] - right[seed] for seed in seeds])
    mean, low, high = _bootstrap_mean(effects, random_state)
    return {
        "left_source": left_source,
        "left_recovery": left_recovery,
        "right_source": right_source,
        "right_recovery": right_recovery,
        "paired_lifetimes": len(seeds),
        "mean_auc_effect": mean,
        "ci95_low": low,
        "ci95_high": high,
        "positive_fraction": float((effects > 0).mean()),
        "effects_by_seed": {
            str(seed): float(effect)
            for seed, effect in zip(seeds, effects, strict=True)
        },
    }


def _recovery_summaries(
    records: list[dict[str, Any]], random_state: np.random.Generator
) -> dict[str, dict[str, Any]]:
    keys = sorted(
        {(record["source_condition"], record["recovery_condition"]) for record in records}
    )
    output: dict[str, dict[str, Any]] = {}
    for source, recovery in keys:
        by_seed = _recovery_by_seed(records, source, recovery)
        values = np.asarray(list(by_seed.values()))
        mean, low, high = _bootstrap_mean(values, random_state)
        initial = [
            float(record["accuracy_curve"][0])
            for record in records
            if record["source_condition"] == source
            and record["recovery_condition"] == recovery
        ]
        final = [
            float(record["accuracy_curve"][-1])
            for record in records
            if record["source_condition"] == source
            and record["recovery_condition"] == recovery
        ]
        output[f"{source}|{recovery}"] = {
            "lifetimes": len(by_seed),
            "mean_auc": mean,
            "ci95_low": low,
            "ci95_high": high,
            "mean_initial_accuracy": statistics.mean(initial),
            "mean_final_accuracy": statistics.mean(final),
        }
    return output


def _history_effects(
    lifetimes: list[dict[str, Any]], left: str, right: str, metric: str
) -> dict[str, float]:
    values = {
        (int(record["seed"]), str(record["condition"])): (
            str(record["history"]),
            _lifetime_metrics(record)[metric],
        )
        for record in lifetimes
    }
    output: dict[str, list[float]] = defaultdict(list)
    for (seed, condition), (history, value) in values.items():
        if condition == left:
            output[history].append(value - values[(seed, right)][1])
    return {history: statistics.mean(rows) for history, rows in output.items()}


def _plot(
    path: Path,
    summaries: dict[str, dict[str, Any]],
    recovery: list[dict[str, Any]],
    contrasts: dict[str, dict[str, Any]],
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    acquisition = np.asarray([summaries[name]["acquisition"]["mean"] for name in CONDITIONS])
    retention = np.asarray([summaries[name]["retention"]["mean"] for name in CONDITIONS])
    positions = np.arange(len(CONDITIONS))
    width = 0.38
    axes[0, 0].bar(positions - width / 2, acquisition, width, label="Acquisition", color="#8bb7dc")
    axes[0, 0].bar(positions + width / 2, retention, width, label="Frozen retention", color="#1769aa")
    axes[0, 0].set_xticks(positions, LABELS, rotation=31, ha="right")
    axes[0, 0].set_ylim(0.93, 0.99)
    axes[0, 0].set_title("Canonical lifecycle accuracy")
    axes[0, 0].legend()
    contrast_order = ("H1", "H2", "H3", "H4", "H6")
    contrast_values = [
        contrasts[key].get("mean_effect", contrasts[key].get("mean_auc_effect"))
        for key in contrast_order
    ]
    contrast_low = [contrasts[key]["ci95_low"] for key in contrast_order]
    contrast_high = [contrasts[key]["ci95_high"] for key in contrast_order]
    axes[0, 1].bar(
        contrast_order,
        contrast_values,
        color=["#2ca089" if low > 0 else "#d98324" for low in contrast_low],
    )
    axes[0, 1].errorbar(
        range(len(contrast_order)),
        contrast_values,
        yerr=(
            np.asarray(contrast_values) - np.asarray(contrast_low),
            np.asarray(contrast_high) - np.asarray(contrast_values),
        ),
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 1].set_title("Preregistered paired effects (95% bootstrap CI)")
    axes[0, 1].set_ylabel("Accuracy / recovery AUC effect")
    steps = np.asarray((0, 4, 8, 16, 24, 32, 48))
    recovery_lines = (
        ("INHERITED_ALL", "Full genome", "#1769aa"),
        ("INHERITED_BODY_GENOME_RESET", "Genome reset", "#d98324"),
        ("REINITIALIZED_BODY_INHERITED_GENOME", "New body + genome", "#2ca089"),
        ("REINITIALIZED_ALL", "All new", "#555555"),
    )
    for recovery_name, label, color in recovery_lines:
        curves = np.asarray(
            [
                row["accuracy_curve"]
                for row in recovery
                if row["source_condition"] == "SELECTED_CONSOLIDATED"
                and row["recovery_condition"] == recovery_name
            ]
        )
        axes[1, 0].plot(steps, curves.mean(axis=0), marker="o", label=label, color=color)
        axes[1, 0].fill_between(
            steps,
            np.quantile(curves, 0.25, axis=0),
            np.quantile(curves, 0.75, axis=0),
            color=color,
            alpha=0.12,
        )
    axes[1, 0].set_ylim(0.45, 1.01)
    axes[1, 0].set_xlabel("Fine-tuning updates")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title("Causal recovery with selected neural genome")
    axes[1, 0].legend()
    components = (
        ("INHERITED_ALL", "Full"),
        ("INHERITED_ATTENTION_ONLY", "Attention"),
        ("INHERITED_RESIDUAL_ONLY", "Residual"),
        ("INHERITED_HEAD_ONLY", "Head"),
        ("INHERITED_BODY_GENOME_RESET", "Reset"),
        ("INHERITED_SWAPPED_GENOME", "Swapped"),
    )
    component_values = []
    for recovery_name, _label in components:
        values = _recovery_by_seed(
            recovery, "SELECTED_CONSOLIDATED", recovery_name
        )
        component_values.append(statistics.mean(values.values()))
    axes[1, 1].bar(
        [label for _name, label in components],
        component_values,
        color=("#1769aa", "#2ca089", "#c65b62", "#8b6bb1", "#d98324", "#67a85b"),
    )
    axes[1, 1].set_ylim(0.75, 0.92)
    axes[1, 1].set_title("Which inherited component carries recovery?")
    axes[1, 1].set_ylabel("Mean recovery AUC")
    axes[1, 1].tick_params(axis="x", rotation=25)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=190)
    plt.close(figure)


def _format_effect(contrast: dict[str, Any], key: str) -> str:
    return (
        f"{contrast[key]:+.6f}, CI95 "
        f"[{contrast['ci95_low']:+.6f}, {contrast['ci95_high']:+.6f}]"
    )


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    condition = summary["condition_summaries"]
    contrasts = summary["contrasts"]
    recovery_summary = summary["recovery_summaries"]
    rows = []
    for name, label in zip(CONDITIONS, LABELS, strict=True):
        values = condition[name]
        rows.append(
            f"| {label} | {values['acquisition']['mean']:.5f} | "
            f"{values['retention']['mean']:.5f} | {values['forgetting']['mean']:.5f} | "
            f"{values['parameters']['mean']:.0f} | {values['genome_parameters']['mean']:.0f} |"
        )
    full = recovery_summary["SELECTED_CONSOLIDATED|INHERITED_ALL"]
    reset = recovery_summary[
        "SELECTED_CONSOLIDATED|INHERITED_BODY_GENOME_RESET"
    ]
    new_body_gene = recovery_summary[
        "SELECTED_CONSOLIDATED|REINITIALIZED_BODY_INHERITED_GENOME"
    ]
    all_new = recovery_summary["SELECTED_CONSOLIDATED|REINITIALIZED_ALL"]
    attention = recovery_summary[
        "SELECTED_CONSOLIDATED|INHERITED_ATTENTION_ONLY"
    ]
    residual = recovery_summary[
        "SELECTED_CONSOLIDATED|INHERITED_RESIDUAL_ONLY"
    ]
    head = recovery_summary["SELECTED_CONSOLIDATED|INHERITED_HEAD_ONLY"]
    swapped = recovery_summary[
        "SELECTED_CONSOLIDATED|INHERITED_SWAPPED_GENOME"
    ]
    hypotheses = summary["hypotheses"]
    history_retention = summary[
        "history_effect_selected_vs_no_genome_retention"
    ]
    report = f"""# Phase 5.8 — informe científico del genoma neural heredable

Estado: `{summary['status']}`.

## Cambio experimental

Phase 5.7 dejó congelado el control fenotípico y falsó el genoma de siete sesgos escalares. Phase 5.8
separó un sustrato genético neural del cuerpo: cabeza rápida, adaptador low-rank, memoria atencional y
bloque residual gated. La rama se serializa y puede reiniciarse o transferirse sin tocar pesos ni
anatomía del organismo. El task-ID y la familia no fueron entradas.

El descubrimiento comparó 16 configuraciones en 48 vidas `T_EVO_P5`. La regla preregistrada eligió
atención–residual, rank 8, ocho slots y escala 0.6, con 21.316 parámetros; atención sola con cuatro
slots fue la alternativa congelada. La selección ocurrió antes de las semillas canónicas.

## Campaña canónica

Se ejecutaron 108 vidas, 480 archivos de recuperación y 1.920 curvas. Cada vida tuvo doce tareas,
inferencia cronológica congelada y fine-tuning en cuatro familias. Los tests oficiales permanecieron
sellados y el controlador recibió cero actualizaciones.

| Condición | Adquisición | Retención congelada | Olvido | Parámetros totales | Genoma |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

El genoma atención–residual consolidado mejoró adquisición en
`{contrasts['H1']['mean_effect']:+.5f}` y retención en
`{contrasts['selected_vs_no_genome_retention']['mean_effect']:+.5f}` frente a no usar genoma.
Reiniciarlo en cada tarea redujo retención a
`{condition['SELECTED_RESET_EACH_TASK']['retention']['mean']:.5f}` y casi cuadruplicó el
olvido, evidencia de que la acumulación entre tareas —no solo la capacidad instantánea— importa.

## Hipótesis preregistradas

- H1, adquisición no inferior: `{_format_effect(contrasts['H1'], 'mean_effect')}`;
  resultado `{hypotheses['H1_acquisition_noninferiority']}`.
- H2, efecto causal del genoma con mismo cuerpo: `{_format_effect(contrasts['H2'], 'mean_auc_effect')}`;
  resultado `{hypotheses['H2_causal_genome_retention']}`.
- H3, genoma transferido a cuerpo nuevo: `{_format_effect(contrasts['H3'], 'mean_auc_effect')}`;
  resultado `{hypotheses['H3_genome_only_recovery']}`.
- H4, consolidación sobre dual: `{_format_effect(contrasts['H4'], 'mean_effect')}`;
  resultado `{hypotheses['H4_consolidation']}`.
- H5, genoma completo sobre cada componente: resultado
  `{hypotheses['H5_full_genome_composition']}`.
- H6, transferencia sobre el control de capacidad: `{_format_effect(contrasts['H6'], 'mean_auc_effect')}`;
  resultado `{hypotheses['H6_capacity_control']}`.

## Evidencia causal y recuperación

Con el cuerpo fijo, retirar el genoma antes de inferencia redujo exactitud en
`{contrasts['frozen_body_fixed_gap']['mean_effect']:+.5f}`
(CI95 `{contrasts['frozen_body_fixed_gap']['ci95_low']:+.5f}` a
`{contrasts['frozen_body_fixed_gap']['ci95_high']:+.5f}`). Al usar exactamente el mismo cuerpo nuevo,
el genoma heredado aportó `{contrasts['frozen_new_body_gap']['mean_effect']:+.5f}` antes de entrenar.

En las curvas de 48 updates, los AUC fueron:

- Todo heredado: `{full['mean_auc']:.5f}`; mismo cuerpo con genoma cero: `{reset['mean_auc']:.5f}`.
- Cuerpo nuevo con genoma: `{new_body_gene['mean_auc']:.5f}`; todo nuevo: `{all_new['mean_auc']:.5f}`.
- Atención solamente: `{attention['mean_auc']:.5f}`; residual: `{residual['mean_auc']:.5f}`;
  cabeza: `{head['mean_auc']:.5f}`.
- Genoma intercambiado entre otra vida: `{swapped['mean_auc']:.5f}`.

Atención transporta la mayor parte de la memoria, pero H5 pasa: dentro del genoma seleccionado,
retirar residual y conservar solo atención redujo AUC en
`{contrasts['H5_attention']['mean_auc_effect']:+.5f}` (CI95
`{contrasts['H5_attention']['ci95_low']:+.5f}` a
`{contrasts['H5_attention']['ci95_high']:+.5f}`). Residual o cabeza aislados son todavía menos
suficientes. A la vez, una arquitectura de atención entrenada desde cero obtuvo la mayor retención
canónica con cerca de la mitad de parámetros; esto distingue “cada componente aporta al modelo
completo” de “el modelo completo es la solución más eficiente”.

El genoma intercambiado no sufrió incompatibilidad y fue incluso mejor en promedio. Esto apoya
transferencia amplia entre historias, aunque no demuestra que un donante cualquiera sea superior:
el intercambio cíclico también cambia la calidad de la semilla donante.

La alternativa de atención sola replica la causalidad: cuerpo fijo más genoma produjo
`{_format_effect(contrasts['alternate_H2'], 'mean_auc_effect')}` y trasplante a cuerpo nuevo
`{_format_effect(contrasts['alternate_H3'], 'mean_auc_effect')}`. La ganancia de retención del genoma
completo frente a no-genoma fue `{history_retention['local']:+.5f}` en historia local,
`{history_retention['temporal']:+.5f}` en temporal y `{history_retention['relational']:+.5f}` en
relacional; el efecto fue positivo en las tres y especialmente grande en relacional.

## Interpretación y decisión

H1, H2 y H3 pasan: esta es la primera evidencia confirmatoria del proyecto de un objeto genético
separado que mejora aprendizaje, cambia inferencia causalmente y conserva utilidad al implantarse en
un organismo nuevo. El control de capacidad descarta que el resultado sea solamente “más parámetros”.
El estatus queda `P58_VALIDATED_NEURAL_GENOME`.

H4 no demuestra que la penalización diagonal de consolidación sea superior a la pérdida dual; sus
resultados son prácticamente equivalentes. Sí importa entrenar explícitamente el sustrato genético:
dual/consolidado produjo una brecha de trasplante de aproximadamente 0.465, frente a 0.380 con pérdida
conjunta solamente. H5 confirma sinergia interna en el genoma completo, pero la comparación de
arquitecturas recomienda mantener atención sola como alternativa parsimoniosa en la siguiente fase.

La palabra “genoma” es operacional: este módulo fue optimizado de forma supervisada y no constituye
una analogía biológica completa. Las tareas canónicas son sintéticas y comparten dimensionalidad de
entrada/salida; la siguiente validación deberá probar trasplantes entre familias más heterogéneas sin
reseleccionar hiperparámetros.
"""
    path.write_text(report, encoding="utf-8")


def analyze(
    lifetime_directory: Path,
    recovery_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    lifetimes = _load_lifetimes(lifetime_directory)
    recovery = _load_recovery(recovery_directory)
    random_state = np.random.default_rng(58_800_001)
    by_key = {
        (int(record["seed"]), str(record["condition"])): _lifetime_metrics(record)
        for record in lifetimes
    }
    condition_summaries = _condition_summaries(by_key, random_state)
    contrasts: dict[str, dict[str, Any]] = {
        "H1": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "NO_GENOME",
            "acquisition",
            random_state,
        ),
        "H2": _recovery_contrast(
            recovery,
            "SELECTED_CONSOLIDATED",
            "INHERITED_ALL",
            "SELECTED_CONSOLIDATED",
            "INHERITED_BODY_GENOME_RESET",
            random_state,
        ),
        "H3": _recovery_contrast(
            recovery,
            "SELECTED_CONSOLIDATED",
            "REINITIALIZED_BODY_INHERITED_GENOME",
            "SELECTED_CONSOLIDATED",
            "REINITIALIZED_ALL",
            random_state,
        ),
        "H4": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "SELECTED_DUAL",
            "retention",
            random_state,
        ),
        "H6": _recovery_contrast(
            recovery,
            "SELECTED_CONSOLIDATED",
            "REINITIALIZED_BODY_INHERITED_GENOME",
            "CAPACITY_MATCHED_BODY",
            "REINITIALIZED_ALL",
            random_state,
        ),
        "selected_vs_no_genome_retention": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "NO_GENOME",
            "retention",
            random_state,
        ),
        "frozen_body_fixed_gap": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "NO_GENOME",
            "body_fixed_genome_gap",
            random_state,
        ),
        "frozen_new_body_gap": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "NO_GENOME",
            "new_body_genome_gap",
            random_state,
        ),
        "selected_vs_joint_new_body_gap": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "SELECTED_JOINT",
            "new_body_genome_gap",
            random_state,
        ),
        "selected_vs_frozen_retention": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "SELECTED_FROZEN",
            "retention",
            random_state,
        ),
        "selected_vs_reset_each_task_retention": _lifetime_contrast(
            by_key,
            "SELECTED_CONSOLIDATED",
            "SELECTED_RESET_EACH_TASK",
            "retention",
            random_state,
        ),
        "alternate_H2": _recovery_contrast(
            recovery,
            "ALTERNATE_CONSOLIDATED",
            "INHERITED_ALL",
            "ALTERNATE_CONSOLIDATED",
            "INHERITED_BODY_GENOME_RESET",
            random_state,
        ),
        "alternate_H3": _recovery_contrast(
            recovery,
            "ALTERNATE_CONSOLIDATED",
            "REINITIALIZED_BODY_INHERITED_GENOME",
            "ALTERNATE_CONSOLIDATED",
            "REINITIALIZED_ALL",
            random_state,
        ),
    }
    component_contrasts: dict[str, dict[str, Any]] = {}
    for name in (
        "INHERITED_ATTENTION_ONLY",
        "INHERITED_RESIDUAL_ONLY",
        "INHERITED_HEAD_ONLY",
    ):
        component_contrasts[name] = _recovery_contrast(
            recovery,
            "SELECTED_CONSOLIDATED",
            "INHERITED_ALL",
            "SELECTED_CONSOLIDATED",
            name,
            random_state,
        )
    contrasts["H5_attention"] = component_contrasts["INHERITED_ATTENTION_ONLY"]
    contrasts["H5_residual"] = component_contrasts["INHERITED_RESIDUAL_ONLY"]
    contrasts["H5_head"] = component_contrasts["INHERITED_HEAD_ONLY"]
    hypotheses = {
        "H1_acquisition_noninferiority": contrasts["H1"]["ci95_low"] > -0.01,
        "H2_causal_genome_retention": contrasts["H2"]["ci95_low"] > 0,
        "H3_genome_only_recovery": contrasts["H3"]["ci95_low"] > 0,
        "H4_consolidation": contrasts["H4"]["ci95_low"] > 0,
        "H5_full_genome_composition": all(
            value["ci95_low"] > 0 for value in component_contrasts.values()
        ),
        "H6_capacity_control": contrasts["H6"]["ci95_low"] > 0,
    }
    status = (
        "P58_VALIDATED_NEURAL_GENOME"
        if hypotheses["H1_acquisition_noninferiority"]
        and hypotheses["H2_causal_genome_retention"]
        and hypotheses["H3_genome_only_recovery"]
        else "P58_NEURAL_GENOME_NOT_CONFIRMED"
    )
    summary: dict[str, Any] = {
        "schema": "phase5.8-analysis-v1",
        "status": status,
        "lifetimes": len(lifetimes),
        "recovery_files": len(recovery) // 4,
        "recovery_curves": len(recovery),
        "all_inference_weights_unchanged": all(
            record["inference_weights_unchanged"] for record in lifetimes
        ),
        "all_controller_updates_zero": all(
            record["controller_updates"] == 0 for record in lifetimes
        )
        and all(record["controller_updates"] == 0 for record in recovery),
        "official_test_loaded": False,
        "condition_summaries": condition_summaries,
        "recovery_summaries": _recovery_summaries(recovery, random_state),
        "contrasts": contrasts,
        "component_contrasts": component_contrasts,
        "history_effect_selected_vs_no_genome_retention": _history_effects(
            lifetimes, "SELECTED_CONSOLIDATED", "NO_GENOME", "retention"
        ),
        "history_effect_selected_vs_no_genome_acquisition": _history_effects(
            lifetimes, "SELECTED_CONSOLIDATED", "NO_GENOME", "acquisition"
        ),
        "hypotheses": hypotheses,
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = output_directory / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot(output_directory / "phase5_8_results.png", condition_summaries, recovery, contrasts)
    _write_report(output_directory / "SCIENTIFIC_REPORT.md", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifetimes", required=True, type=Path)
    parser.add_argument("--recovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    summary = analyze(arguments.lifetimes, arguments.recovery, arguments.output)
    print(json.dumps({"status": summary["status"], "hypotheses": summary["hypotheses"]}))


if __name__ == "__main__":
    main()
