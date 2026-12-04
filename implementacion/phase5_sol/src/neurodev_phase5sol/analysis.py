"""Analisis descriptivo reproducible de los pilotos discovery de Phase 5-SOL.

Este modulo no ejecuta entrenamiento ni habilita lenguaje confirmatorio. Valida
artefactos ya escritos, resume endpoints/AUC y calcula contrastes pareados de
caracter exclusivamente piloto.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from neurodev_phase5sol.io import (
    canonical_json_sha256,
    sha256_file,
    write_json_atomic,
)

ARENA_SCHEMA: Final = "phase5-sol-arena-pilot-v1"
MODAL_SCHEMA: Final = "phase5-sol-modal-pilot-v1"
ANALYSIS_SCHEMA: Final = "phase5-sol-discovery-analysis-v1"
CONDITIONS: Final = (
    "SOL_FULL_T2",
    "SOL_T1",
    "SOL_NO_PATTERN_SHAM",
)
SPLITS: Final = (
    "train_discovery",
    "held_out_composition",
    "held_out_depth",
)
COMPARATORS: Final = ("SOL_T1", "SOL_NO_PATTERN_SHAM")
SHA256_LENGTH: Final = 64


@dataclass(frozen=True, slots=True)
class _PilotRecord:
    path: Path
    file_sha256: str
    payload: dict[str, Any]

    @property
    def seed(self) -> int:
        return _integer(self.payload.get("seed"), "seed")

    @property
    def condition(self) -> str:
        return _condition(self.payload.get("condition"))


def analyze_discovery_pilots(
    root: Path,
    *,
    output_path: Path | None = None,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 5_900_731,
) -> dict[str, Any]:
    """Valida y resume resultados discovery existentes bajo ``root``.

    Los tres brazos deben contener exactamente los mismos seeds. Los intervalos
    bootstrap describen la media de los deltas pareados y no constituyen tests
    confirmatorios ni corrigen multiplicidad.
    """

    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int):
        raise TypeError("bootstrap_seed must be an integer")
    arena_records, modal_records, ignored_sidecars = _load_records(root)
    if not arena_records:
        raise ValueError(f"no {ARENA_SCHEMA} results found under {root}")
    _validate_unique_pairs(arena_records, label="arena")
    _validate_balanced_seed_sets(arena_records, label="arena")
    for record in arena_records:
        _validate_arena_record(record)
    _require_common_hash(arena_records, _arena_spec_hash, "arena_spec_hash")
    _require_common_hash(arena_records, _algebra_blueprint_hash, "algebra blueprint")
    arena_config_hash = _require_common_payload_hash(
        arena_records,
        field="config",
        label="arena config",
    )

    modal_summary: dict[str, Any]
    if modal_records:
        _validate_unique_pairs(modal_records, label="modal")
        _validate_balanced_seed_sets(modal_records, label="modal")
        for record in modal_records:
            _validate_modal_record(record)
        _require_common_hash(modal_records, _modal_arena_spec_hash, "modal arena_spec_hash")
        modal_config_hash = _require_common_payload_hash(
            modal_records,
            field="config",
            label="modal config",
        )
        modal_schedule_hash = _require_common_payload_hash(
            modal_records,
            field="schedule",
            label="modal schedule",
        )
        modal_summary = _summarize_modal(
            modal_records,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        modal_summary["config_hash"] = modal_config_hash
        modal_summary["schedule_hash"] = modal_schedule_hash
    else:
        modal_summary = {
            "status": "NOT_AVAILABLE",
            "runs": 0,
            "schema_validation": "PRUDENTIAL_MODAL_V1_EXTRAS_ALLOWED",
        }

    manifest = _manifest([*arena_records, *modal_records], root)
    payload: dict[str, Any] = {
        "schema": ANALYSIS_SCHEMA,
        "status": "PILOT_DISCOVERY_ONLY_NOT_CONFIRMATORY",
        "scientific_claims_allowed": False,
        "confirmatory_language_allowed": False,
        "multiplicity_control_applied": False,
        "warning": (
            "Descriptive discovery analysis only; bootstrap intervals are uncertainty "
            "summaries, not confirmatory evidence."
        ),
        "analysis_config": {
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_target": "paired_delta_mean",
            "bootstrap_interval": "deterministic_percentile_95",
            "sd_definition": "sample_sd_zero_for_singleton",
            "positive_fraction_definition": "strictly_greater_than_zero",
            "underpowered_threshold": 6,
        },
        "input_manifest": manifest,
        "ignored_sidecar_json_files": ignored_sidecars,
        "arena": _summarize_arena(
            arena_records,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
            config_hash=arena_config_hash,
        ),
        "modal": modal_summary,
    }
    payload["analysis_input_hash"] = canonical_json_sha256(
        {
            "analysis_config": payload["analysis_config"],
            "input_manifest": manifest,
        }
    )
    primitive = _json_primitive_roundtrip(payload)
    if output_path is not None:
        write_json_atomic(output_path, primitive)
    return primitive


def analyze_pilot_directory(
    root: Path,
    output_path: Path | None = None,
    *,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 5_900_731,
) -> dict[str, Any]:
    """Alias explicito para integraciones que tratan el input como directorio."""

    return analyze_discovery_pilots(
        root,
        output_path=output_path,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )


def _load_records(root: Path) -> tuple[list[_PilotRecord], list[_PilotRecord], int]:
    if not root.is_dir():
        raise NotADirectoryError(root)
    arena: list[_PilotRecord] = []
    modal: list[_PilotRecord] = []
    ignored_sidecars = 0
    for path in sorted(root.rglob("*.json")):
        if path.name.endswith(".sha256.json"):
            ignored_sidecars += 1
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read JSON result {path}") from error
        if not isinstance(raw, dict):
            continue
        payload = {str(key): value for key, value in raw.items()}
        schema = payload.get("schema")
        if schema not in (ARENA_SCHEMA, MODAL_SCHEMA):
            continue
        record = _PilotRecord(path.resolve(), sha256_file(path), payload)
        if schema == ARENA_SCHEMA:
            arena.append(record)
        else:
            modal.append(record)
    return arena, modal, ignored_sidecars


def _validate_arena_record(record: _PilotRecord) -> None:
    payload = record.payload
    _validate_discovery_header(payload, record.path)
    audit = _mapping(payload.get("arena_audit"), "arena_audit", record.path)
    _sha256(audit.get("arena_spec_hash"), "arena_audit.arena_spec_hash", record.path)
    if audit.get("confirmatory_test_created") is not False:
        raise ValueError(f"confirmatory arena flag is invalid in {record.path}")
    if audit.get("zero_graph_overlap") is not True:
        raise ValueError(f"arena graph overlap audit failed in {record.path}")
    architecture = _mapping(payload.get("architecture"), "architecture", record.path)
    recycler = _mapping(architecture.get("recycler"), "architecture.recycler", record.path)
    _sha256(
        recycler.get("algebra_blueprint_hash"),
        "architecture.recycler.algebra_blueprint_hash",
        record.path,
    )
    integrity = _mapping(payload.get("integrity"), "integrity", record.path)
    before = _sha256(
        integrity.get("model_hash_before_frozen_eval"),
        "integrity.model_hash_before_frozen_eval",
        record.path,
    )
    after = _sha256(
        integrity.get("model_hash_after_frozen_eval"),
        "integrity.model_hash_after_frozen_eval",
        record.path,
    )
    if integrity.get("frozen_eval_unchanged") is not True or before != after:
        raise ValueError(f"frozen arena evaluation changed state in {record.path}")
    _validate_no_forbidden_data(integrity, record.path)
    if integrity.get("memory_writes") != 0:
        raise ValueError(f"arena evaluation/training memory writes are nonzero in {record.path}")
    curves = _mapping(payload.get("curves"), "curves", record.path)
    auc = _mapping(payload.get("auc"), "auc", record.path)
    if set(curves) != set(SPLITS) or set(auc) != set(SPLITS):
        raise ValueError(f"arena split set is invalid in {record.path}")
    for split in SPLITS:
        rows = _sequence(curves[split], f"curves.{split}", record.path)
        if not rows:
            raise ValueError(f"empty curve for {split} in {record.path}")
        previous = -math.inf
        for index, item in enumerate(rows):
            row = _mapping(item, f"curves.{split}[{index}]", record.path)
            step = _finite_number(row.get("step"), "curve step", record.path)
            score = _finite_number(row.get("score"), "curve score", record.path)
            if step < previous or not 0.0 <= score <= 1.0:
                raise ValueError(f"invalid curve for {split} in {record.path}")
            previous = step
        area = _finite_number(auc[split], f"auc.{split}", record.path)
        if not 0.0 <= area <= 1.0:
            raise ValueError(f"invalid AUC for {split} in {record.path}")


def _validate_modal_record(record: _PilotRecord) -> None:
    payload = record.payload
    _validate_discovery_header(payload, record.path)
    _sha256(payload.get("arena_spec_hash"), "arena_spec_hash", record.path)
    integrity = _mapping(payload.get("integrity"), "integrity", record.path)
    if integrity.get("all_frozen_evaluations_unchanged") is not True:
        raise ValueError(f"a modal frozen evaluation changed state in {record.path}")
    if integrity.get("training_memory_writes") != 0:
        raise ValueError(f"modal training memory writes are nonzero in {record.path}")
    if integrity.get("evaluation_memory_writes") != 0:
        raise ValueError(f"modal evaluation memory writes are nonzero in {record.path}")
    _sha256(integrity.get("final_model_hash"), "integrity.final_model_hash", record.path)
    checks = _sequence(
        integrity.get("frozen_evaluation_checks"),
        "integrity.frozen_evaluation_checks",
        record.path,
    )
    if not checks:
        raise ValueError(f"modal frozen evaluation checks are empty in {record.path}")
    mechanism_check_seen = False
    for index, raw_check in enumerate(checks):
        check = _mapping(raw_check, f"frozen_evaluation_checks[{index}]", record.path)
        before = _sha256(check.get("model_hash_before"), "model_hash_before", record.path)
        after = _sha256(check.get("model_hash_after"), "model_hash_after", record.path)
        if check.get("unchanged") is not True or before != after:
            raise ValueError(f"modal frozen check {index} failed in {record.path}")
        if check.get("memory_writes") != 0:
            raise ValueError(f"modal frozen check {index} wrote memory in {record.path}")
        if check.get("context") == "mechanism_probe_matrix":
            mechanism_check_seen = True
            if check.get("recycler_iterations_restored") is not True:
                raise ValueError(
                    f"modal mechanism probe did not restore recycler iterations in {record.path}"
                )
    _validate_no_forbidden_data(integrity, record.path)
    metrics = _mapping(payload.get("metrics"), "metrics", record.path)
    for group in ("adaptation_auc", "retention", "recovery"):
        grouped = _mapping(metrics.get(group), f"metrics.{group}", record.path)
        if not grouped:
            raise ValueError(f"empty modal metric group {group} in {record.path}")
        _flatten_optional_numbers(grouped, path=group, source=record.path)
    if "mechanism_probes" in payload:
        probes = _mapping(payload["mechanism_probes"], "mechanism_probes", record.path)
        if not probes:
            raise ValueError(f"empty mechanism_probes in {record.path}")
        _flatten_nullable_numbers(probes, path="", source=record.path)
        if not mechanism_check_seen:
            raise ValueError(f"mechanism probe integrity check is missing in {record.path}")


def _validate_discovery_header(payload: Mapping[str, Any], source: Path) -> None:
    _integer(payload.get("seed"), f"seed in {source}")
    _condition(payload.get("condition"))
    if payload.get("status") != "TECHNICAL_DISCOVERY_ONLY":
        raise ValueError(f"non-discovery status in {source}")
    if payload.get("scientific_claims_allowed") is not False:
        raise ValueError(f"scientific claim flag must be false in {source}")


def _validate_no_forbidden_data(integrity: Mapping[str, Any], source: Path) -> None:
    false_fields = (
        "legacy_data_loaded",
        "legacy_validation_or_test_loaded",
        "new_external_data_loaded",
        "confirmatory_arena_created",
    )
    for field in false_fields:
        if field in integrity and integrity[field] is not False:
            raise ValueError(f"forbidden integrity flag {field} in {source}")


def _summarize_arena(
    records: Sequence[_PilotRecord],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    config_hash: str,
) -> dict[str, Any]:
    by_condition = _by_condition(records)
    conditions: dict[str, Any] = {}
    for condition in CONDITIONS:
        selected = by_condition[condition]
        conditions[condition] = {
            "runs": len(selected),
            "seeds": sorted(record.seed for record in selected),
            "endpoint": {
                split: _descriptive(
                    [_arena_endpoint(record, split) for record in selected]
                )
                for split in SPLITS
            },
            "auc": {
                split: _descriptive([_arena_auc(record, split) for record in selected])
                for split in SPLITS
            },
        }
    comparisons: dict[str, Any] = {}
    for comparator in COMPARATORS:
        label = f"SOL_FULL_T2_minus_{comparator}"
        comparisons[label] = {
            "direction": f"SOL_FULL_T2 - {comparator}",
            "endpoint": {
                split: _paired_delta(
                    by_condition["SOL_FULL_T2"],
                    by_condition[comparator],
                    value=lambda record, selected_split=split: _arena_endpoint(
                        record, selected_split
                    ),
                    label=f"arena/{label}/endpoint/{split}",
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
                for split in SPLITS
            },
            "auc": {
                split: _paired_delta(
                    by_condition["SOL_FULL_T2"],
                    by_condition[comparator],
                    value=lambda record, selected_split=split: _arena_auc(
                        record, selected_split
                    ),
                    label=f"arena/{label}/auc/{split}",
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
                for split in SPLITS
            },
        }
    return {
        "status": "DESCRIPTIVE_DISCOVERY_ONLY",
        "schema": ARENA_SCHEMA,
        "runs": len(records),
        "config_hash": config_hash,
        "arena_spec_hash": _arena_spec_hash(records[0]),
        "algebra_blueprint_hash": _algebra_blueprint_hash(records[0]),
        "conditions": conditions,
        "paired_comparisons": comparisons,
    }


def _summarize_modal(
    records: Sequence[_PilotRecord],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    by_condition = _by_condition(records)
    extracted = {
        (record.condition, record.seed): _modal_metrics(record) for record in records
    }
    conditions: dict[str, Any] = {}
    for condition in CONDITIONS:
        selected = by_condition[condition]
        conditions[condition] = {
            "runs": len(selected),
            "seeds": sorted(record.seed for record in selected),
            "metrics": {
                group: _modal_condition_group(selected, extracted, group)
                for group in ("adaptation", "retention", "recovery")
            },
        }
    comparisons: dict[str, Any] = {}
    for comparator in COMPARATORS:
        label = f"SOL_FULL_T2_minus_{comparator}"
        comparisons[label] = {
            "direction": f"SOL_FULL_T2 - {comparator}",
            "metrics": {
                group: _modal_paired_group(
                    by_condition["SOL_FULL_T2"],
                    by_condition[comparator],
                    extracted,
                    group,
                    label=f"modal/{label}/{group}",
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
                for group in ("adaptation", "retention", "recovery")
            },
        }
    probe_presence = ["mechanism_probes" in record.payload for record in records]
    if any(probe_presence) and not all(probe_presence):
        raise ValueError("mechanism_probes are present only for a subset of modal runs")
    mechanism_probes = (
        _summarize_mechanism_probes(
            records,
            by_condition,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        if all(probe_presence)
        else {
            "status": "NOT_AVAILABLE",
            "null_values_imputed": False,
            "causal_claims_allowed": False,
        }
    )
    return {
        "status": "DESCRIPTIVE_DISCOVERY_ONLY",
        "schema": MODAL_SCHEMA,
        "schema_validation": "PRUDENTIAL_MODAL_V1_EXTRAS_ALLOWED",
        "optional_null_leaves_are_not_imputed": True,
        "runs": len(records),
        "arena_spec_hash": _modal_arena_spec_hash(records[0]),
        "conditions": conditions,
        "paired_comparisons": comparisons,
        "mechanism_probes": mechanism_probes,
    }


def _summarize_mechanism_probes(
    records: Sequence[_PilotRecord],
    by_condition: Mapping[str, list[_PilotRecord]],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    extracted = {
        (record.condition, record.seed): _mechanism_probe_values(record)
        for record in records
    }
    conditions = {
        condition: _probe_condition_summary(
            by_condition[condition],
            extracted,
            label=f"modal/mechanism_probes/{condition}",
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        for condition in CONDITIONS
    }
    comparisons: dict[str, Any] = {}
    for comparator in COMPARATORS:
        label = f"SOL_FULL_T2_minus_{comparator}"
        comparisons[label] = {
            "direction": f"SOL_FULL_T2 - {comparator}",
            "scope": "descriptive_between_trained_model_conditions",
            "metrics": _probe_paired_summary(
                by_condition["SOL_FULL_T2"],
                by_condition[comparator],
                extracted,
                label=f"modal/mechanism_probes/{label}",
                bootstrap_resamples=bootstrap_resamples,
                bootstrap_seed=bootstrap_seed,
            ),
        }
    full_metrics = conditions["SOL_FULL_T2"]["metrics"]
    if not isinstance(full_metrics, dict):
        raise TypeError("FULL_T2 mechanism probe metrics must be an object")
    highlights = {
        "pattern_accuracy_delta": {
            "source_metric": "pattern_accuracy_delta",
            "by_family_split": _highlight_probe_metric(
                full_metrics, "pattern_accuracy_delta"
            ),
        },
        "pattern_only_accuracy": {
            "source_metric": "pattern_only_accuracy",
            "by_family_split": _highlight_probe_metric(
                full_metrics, "pattern_only_accuracy"
            ),
        },
        "t2_minus_t1_accuracy": {
            "source_metric": "t2_minus_t1_accuracy",
            "by_family_split": _highlight_probe_metric(
                full_metrics, "t2_minus_t1_accuracy"
            ),
        },
        "t2_minus_t1_decision_flip_fraction": {
            "source_metric": "t1_decision_flip_fraction",
            "by_family_split": _highlight_probe_metric(
                full_metrics, "t1_decision_flip_fraction"
            ),
        },
        "t2_minus_t1_mean_abs_logit_delta": {
            "source_metric": "t1_mean_abs_logit_delta",
            "by_family_split": _highlight_probe_metric(
                full_metrics, "t1_mean_abs_logit_delta"
            ),
        },
    }
    return {
        "status": "DESCRIPTIVE_INTERNAL_DIAGNOSTIC_ONLY",
        "causal_claims_allowed": False,
        "null_values_imputed": False,
        "interpretation_contract": {
            "pattern_ablation_is_an_internal_diagnostic": True,
            "forced_t1_is_a_within_model_forward_probe": True,
            "forced_t1_is_not_a_cross_model_causal_effect": True,
            "paired_condition_deltas_are_descriptive_only": True,
        },
        "conditions": conditions,
        "full_t2_highlights": highlights,
        "paired_between_model_conditions": comparisons,
    }


def _probe_condition_summary(
    records: Sequence[_PilotRecord],
    extracted: Mapping[tuple[str, int], dict[str, float | None]],
    *,
    label: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    keys = sorted(
        {
            key
            for record in records
            for key in extracted[(record.condition, record.seed)]
        }
    )
    metrics: dict[str, Any] = {}
    for key in keys:
        observed = [
            (record.seed, extracted[(record.condition, record.seed)].get(key))
            for record in records
        ]
        numeric = [(seed, value) for seed, value in observed if value is not None]
        values = [value for _, value in numeric]
        derived_seed = _derived_seed(bootstrap_seed, f"{label}/{key}")
        interval = _bootstrap_mean_interval(values, bootstrap_resamples, derived_seed)
        metrics[key] = {
            **_descriptive(values),
            "power_status": (
                "PILOT_UNDERPOWERED" if len(values) < 6 else "PILOT_DESCRIPTIVE"
            ),
            "values_by_seed": [
                {"seed": seed, "value": value} for seed, value in numeric
            ],
            "missing_or_null_seeds": [
                seed for seed, value in observed if value is None
            ],
            "null_imputed": False,
            "bootstrap_mean_95_ci": {
                "lower": interval[0],
                "upper": interval[1],
                "resamples": bootstrap_resamples,
                "seed": derived_seed,
                "method": "deterministic_percentile_descriptive",
            },
        }
    return {
        "runs": len(records),
        "seeds": sorted(record.seed for record in records),
        "metrics": metrics,
    }


def _probe_paired_summary(
    full: Sequence[_PilotRecord],
    comparator: Sequence[_PilotRecord],
    extracted: Mapping[tuple[str, int], dict[str, float | None]],
    *,
    label: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    keys = sorted(
        {
            key
            for record in (*full, *comparator)
            for key in extracted[(record.condition, record.seed)]
        }
    )
    return {
        key: _paired_delta(
            full,
            comparator,
            value=lambda record, selected_key=key: extracted[
                (record.condition, record.seed)
            ].get(selected_key),
            label=f"{label}/{key}",
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        for key in keys
    }


def _highlight_probe_metric(
    full_metrics: Mapping[str, Any], metric_name: str
) -> dict[str, Any]:
    suffix = f"/{metric_name}"
    return {
        path[: -len(suffix)]: payload
        for path, payload in sorted(full_metrics.items())
        if path.endswith(suffix)
    }


def _modal_condition_group(
    records: Sequence[_PilotRecord],
    extracted: Mapping[tuple[str, int], dict[str, dict[str, float]]],
    group: str,
) -> dict[str, Any]:
    keys = sorted(
        {
            key
            for record in records
            for key in extracted[(record.condition, record.seed)][group]
        }
    )
    result: dict[str, Any] = {}
    for key in keys:
        observed = [
            (record.seed, extracted[(record.condition, record.seed)][group].get(key))
            for record in records
        ]
        numeric = [(seed, value) for seed, value in observed if value is not None]
        result[key] = {
            **_descriptive([value for _, value in numeric]),
            "values_by_seed": [
                {"seed": seed, "value": value} for seed, value in numeric
            ],
            "missing_seeds": [seed for seed, value in observed if value is None],
        }
    return result


def _modal_paired_group(
    full: Sequence[_PilotRecord],
    comparator: Sequence[_PilotRecord],
    extracted: Mapping[tuple[str, int], dict[str, dict[str, float]]],
    group: str,
    *,
    label: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    full_keys = {
        key for record in full for key in extracted[(record.condition, record.seed)][group]
    }
    comparator_keys = {
        key
        for record in comparator
        for key in extracted[(record.condition, record.seed)][group]
    }
    result: dict[str, Any] = {}
    for metric in sorted(full_keys | comparator_keys):
        result[metric] = _paired_delta(
            full,
            comparator,
            value=lambda record, selected_metric=metric: extracted[
                (record.condition, record.seed)
            ][group].get(selected_metric),
            label=f"{label}/{metric}",
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
    return result


def _paired_delta(
    full: Sequence[_PilotRecord],
    comparator: Sequence[_PilotRecord],
    *,
    value: Any,
    label: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    full_by_seed = {record.seed: record for record in full}
    comparator_by_seed = {record.seed: record for record in comparator}
    shared = sorted(set(full_by_seed) & set(comparator_by_seed))
    paired: list[dict[str, Any]] = []
    for seed in shared:
        full_value = value(full_by_seed[seed])
        comparator_value = value(comparator_by_seed[seed])
        if full_value is None or comparator_value is None:
            continue
        paired.append(
            {
                "seed": seed,
                "full": float(full_value),
                "comparator": float(comparator_value),
                "delta": float(full_value) - float(comparator_value),
            }
        )
    deltas = [float(row["delta"]) for row in paired]
    stats = _descriptive(deltas)
    derived_seed = _derived_seed(bootstrap_seed, label)
    interval = _bootstrap_mean_interval(deltas, bootstrap_resamples, derived_seed)
    return {
        "n": len(deltas),
        "power_status": (
            "PILOT_UNDERPOWERED" if len(deltas) < 6 else "PILOT_DESCRIPTIVE"
        ),
        "paired_deltas": paired,
        "ineligible_or_missing_seeds": [
            seed for seed in shared if seed not in {int(row["seed"]) for row in paired}
        ],
        **stats,
        "bootstrap_mean_95_ci": {
            "lower": interval[0],
            "upper": interval[1],
            "resamples": bootstrap_resamples,
            "seed": derived_seed,
            "method": "deterministic_percentile",
        },
    }


def _descriptive(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "sd": None,
            "minimum": None,
            "maximum": None,
            "positive_fraction": None,
        }
    finite = [float(value) for value in values]
    if any(not math.isfinite(value) for value in finite):
        raise ValueError("analysis values must be finite")
    return {
        "n": len(finite),
        "mean": statistics.fmean(finite),
        "median": statistics.median(finite),
        "sd": statistics.stdev(finite) if len(finite) > 1 else 0.0,
        "minimum": min(finite),
        "maximum": max(finite),
        "positive_fraction": sum(value > 0.0 for value in finite) / len(finite),
    }


def _bootstrap_mean_interval(
    values: Sequence[float], resamples: int, seed: int
) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    rng = random.Random(seed)
    size = len(values)
    means = sorted(
        statistics.fmean(values[rng.randrange(size)] for _ in range(size))
        for _ in range(resamples)
    )
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def _modal_metrics(record: _PilotRecord) -> dict[str, dict[str, float]]:
    metrics = _mapping(record.payload.get("metrics"), "metrics", record.path)
    result: dict[str, dict[str, float]] = {}
    source_names = {
        "adaptation": "adaptation_auc",
        "retention": "retention",
        "recovery": "recovery",
    }
    for target, source_name in source_names.items():
        group = _mapping(metrics.get(source_name), f"metrics.{source_name}", record.path)
        result[target] = _flatten_optional_numbers(
            group,
            path="",
            source=record.path,
        )
    return result


def _mechanism_probe_values(record: _PilotRecord) -> dict[str, float | None]:
    probes = _mapping(
        record.payload.get("mechanism_probes"),
        "mechanism_probes",
        record.path,
    )
    return _flatten_nullable_numbers(probes, path="", source=record.path)


def _flatten_nullable_numbers(
    value: Mapping[str, Any],
    *,
    path: str,
    source: Path,
) -> dict[str, float | None]:
    flattened: dict[str, float | None] = {}
    for key in sorted(value):
        child_path = f"{path}/{key}" if path else key
        child = value[key]
        if child is None:
            flattened[child_path] = None
            continue
        if isinstance(child, Mapping):
            flattened.update(
                _flatten_nullable_numbers(child, path=child_path, source=source)
            )
            continue
        if isinstance(child, bool) or not isinstance(child, (int, float)):
            raise TypeError(f"non-numeric mechanism probe {child_path} in {source}")
        number = float(child)
        if not math.isfinite(number):
            raise ValueError(f"non-finite mechanism probe {child_path} in {source}")
        flattened[child_path] = number
    return flattened


def _flatten_optional_numbers(
    value: Mapping[str, Any],
    *,
    path: str,
    source: Path,
) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key in sorted(value):
        child_path = f"{path}/{key}" if path else key
        child = value[key]
        if child is None:
            continue
        if isinstance(child, Mapping):
            flattened.update(
                _flatten_optional_numbers(child, path=child_path, source=source)
            )
            continue
        if isinstance(child, bool) or not isinstance(child, (int, float)):
            raise TypeError(f"non-numeric modal metric {child_path} in {source}")
        number = float(child)
        if not math.isfinite(number):
            raise ValueError(f"non-finite modal metric {child_path} in {source}")
        flattened[child_path] = number
    return flattened


def _arena_endpoint(record: _PilotRecord, split: str) -> float:
    curves = _mapping(record.payload["curves"], "curves", record.path)
    rows = _sequence(curves[split], f"curves.{split}", record.path)
    endpoint = _mapping(rows[-1], f"curves.{split}[-1]", record.path)
    return _finite_number(endpoint.get("score"), "endpoint", record.path)


def _arena_auc(record: _PilotRecord, split: str) -> float:
    auc = _mapping(record.payload["auc"], "auc", record.path)
    return _finite_number(auc[split], f"auc.{split}", record.path)


def _by_condition(records: Sequence[_PilotRecord]) -> dict[str, list[_PilotRecord]]:
    return {
        condition: sorted(
            (record for record in records if record.condition == condition),
            key=lambda record: record.seed,
        )
        for condition in CONDITIONS
    }


def _validate_unique_pairs(records: Sequence[_PilotRecord], *, label: str) -> None:
    observed: dict[tuple[int, str], Path] = {}
    for record in records:
        key = (record.seed, record.condition)
        if key in observed:
            raise ValueError(
                f"duplicate {label} seed/condition {key}: {observed[key]} and {record.path}"
            )
        observed[key] = record.path


def _validate_balanced_seed_sets(records: Sequence[_PilotRecord], *, label: str) -> None:
    seed_sets = {
        condition: {record.seed for record in records if record.condition == condition}
        for condition in CONDITIONS
    }
    missing = [condition for condition, seeds in seed_sets.items() if not seeds]
    if missing:
        raise ValueError(f"{label} is missing conditions: {missing}")
    reference = seed_sets[CONDITIONS[0]]
    if any(seeds != reference for seeds in seed_sets.values()):
        raise ValueError(f"{label} conditions do not share exactly the same seeds: {seed_sets}")


def _require_common_hash(
    records: Sequence[_PilotRecord], extractor: Any, label: str
) -> str:
    values = {str(extractor(record)) for record in records}
    if len(values) != 1:
        raise ValueError(f"mixed {label} values: {sorted(values)}")
    return next(iter(values))


def _require_common_payload_hash(
    records: Sequence[_PilotRecord], *, field: str, label: str
) -> str:
    hashes: set[str] = set()
    for record in records:
        if field not in record.payload:
            raise ValueError(f"missing {field} in {record.path}")
        hashes.add(canonical_json_sha256(record.payload[field]))
    if len(hashes) != 1:
        raise ValueError(f"mixed {label} values")
    return next(iter(hashes))


def _arena_spec_hash(record: _PilotRecord) -> str:
    audit = _mapping(record.payload["arena_audit"], "arena_audit", record.path)
    return _sha256(audit["arena_spec_hash"], "arena_spec_hash", record.path)


def _modal_arena_spec_hash(record: _PilotRecord) -> str:
    return _sha256(record.payload["arena_spec_hash"], "arena_spec_hash", record.path)


def _algebra_blueprint_hash(record: _PilotRecord) -> str:
    architecture = _mapping(record.payload["architecture"], "architecture", record.path)
    recycler = _mapping(architecture["recycler"], "architecture.recycler", record.path)
    return _sha256(
        recycler["algebra_blueprint_hash"], "algebra_blueprint_hash", record.path
    )


def _manifest(records: Sequence[_PilotRecord], root: Path) -> list[dict[str, Any]]:
    resolved_root = root.resolve()
    return [
        {
            "relative_path": str(record.path.relative_to(resolved_root)),
            "schema": str(record.payload["schema"]),
            "seed": record.seed,
            "condition": record.condition,
            "file_sha256": record.file_sha256,
        }
        for record in sorted(records, key=lambda item: str(item.path))
    ]


def _derived_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _mapping(value: Any, label: str, source: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object in {source}")
    return {str(key): item for key, item in value.items()}


def _sequence(value: Any, label: str, source: Path) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be an array in {source}")
    return list(value)


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return int(value)


def _condition(value: Any) -> str:
    if not isinstance(value, str) or value not in CONDITIONS:
        raise ValueError(f"unknown pilot condition: {value!r}")
    return value


def _finite_number(value: Any, label: str, source: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric in {source}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite in {source}")
    return number


def _sha256(value: Any, label: str, source: Path) -> str:
    if (
        not isinstance(value, str)
        or len(value) != SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"invalid {label} in {source}")
    return value


def _json_primitive_roundtrip(payload: Mapping[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise TypeError("analysis payload root must remain an object")
    return cast(dict[str, Any], decoded)


__all__ = ["analyze_discovery_pilots", "analyze_pilot_directory"]
