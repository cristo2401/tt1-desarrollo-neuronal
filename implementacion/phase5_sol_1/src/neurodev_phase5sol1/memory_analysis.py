"""Strict seed-paired analysis for the SOL.1 cross-fragment memory pilot."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from .analysis import write_json_atomic
from .memory_pilot import MemoryCondition, MemoryPilotConfig
from .snapshot import SNAPSHOT_SCHEMA, load_project_snapshot, verify_project_snapshot
from .transactions import state_sha256

MEMORY_ANALYSIS_SCHEMA: Final = "phase5-sol1-episodic-memory-analysis-v1"
MEMORY_ARTIFACT_SCHEMA: Final = "phase5-sol1-episodic-memory-pilot-v1"
MEMORY_LOCKED_CONFIG_SCHEMA: Final = "phase5-sol1-memory-locked-replication-v1"
MEMORY_SNAPSHOT_RELATIVE_PATH: Final = "configs/project_snapshot_prerun_v1.json"
_MEMORY_GATE_MINIMUM_SEEDS: Final = 6
_METRICS: Final = (
    "acquisition_auc",
    "frozen_accuracy",
    "recovery.inherited_auc",
    "recovery.reset_auc",
    "recovery.paired_auc_delta",
)


class MemoryAnalysisError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LockedMemoryDesign:
    """Strict, self-hashed execution contract for the memory replication."""

    path: Path
    manifest_file_sha256: str
    manifest_payload_sha256: str
    seeds: tuple[int, ...]
    conditions: tuple[MemoryCondition, ...]
    pilot_config: MemoryPilotConfig
    pilot_config_payload: dict[str, Any]
    pilot_config_sha256: str
    bootstrap_replicates: int
    bootstrap_seed: int
    device: str
    parallel_workers: int
    mamba_environment: str
    snapshot_path: Path
    snapshot_tree_sha256: str | None
    gate_scope_if_passed: str


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise MemoryAnalysisError(f"{label} must be a lowercase SHA-256")
    return value


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def load_locked_memory_design(
    path: Path,
    *,
    project_root: Path | None = None,
    verify_snapshot: bool = False,
) -> LockedMemoryDesign:
    """Load the one canonical memory grid and optionally verify its project snapshot."""

    resolved = path.resolve()
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MemoryAnalysisError(f"cannot read locked memory config: {resolved}") from error
    if not isinstance(raw, dict):
        raise MemoryAnalysisError("locked memory config root must be an object")
    payload = cast(dict[str, Any], raw)
    expected_keys = {
        "schema_version",
        "phase",
        "status",
        "evidence_class",
        "confirmatory_claims_allowed",
        "external_suite_accessed",
        "technical_result_observed_before_lock",
        "locked_replication_seeds",
        "conditions",
        "expected_runs",
        "model_contract",
        "pilot_config",
        "pilot_config_sha256",
        "primary_contrasts",
        "inheritance_endpoint",
        "analysis",
        "decision_gate",
        "execution",
        "project_snapshot",
        "prohibited_changes_after_lock",
        "manifest_payload_sha256",
    }
    if set(payload) != expected_keys:
        raise MemoryAnalysisError("locked memory config keys mismatch")
    stored_manifest_hash = _sha256(
        payload["manifest_payload_sha256"], "memory manifest payload"
    )
    unhashed = dict(payload)
    del unhashed["manifest_payload_sha256"]
    if _canonical_hash(unhashed) != stored_manifest_hash:
        raise MemoryAnalysisError("locked memory manifest payload hash mismatch")
    if (
        payload["schema_version"] != MEMORY_LOCKED_CONFIG_SCHEMA
        or payload["phase"] != "5-SOL.1-A-MEMORY"
        or payload["status"] != "LOCKED_AFTER_SINGLE_TECHNICAL_SEED_BEFORE_REPLICATION"
        or payload["evidence_class"] != "RETROSPECTIVE_MECHANISTIC_DISCOVERY"
        or payload["confirmatory_claims_allowed"] is not False
        or payload["external_suite_accessed"] is not False
    ):
        raise MemoryAnalysisError("locked memory header/evidence contract is invalid")

    seeds_raw = payload["locked_replication_seeds"]
    if not isinstance(seeds_raw, list) or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds_raw
    ):
        raise MemoryAnalysisError("locked memory seeds must be integers")
    seeds = tuple(cast(list[int], seeds_raw))
    if seeds != tuple(range(59_301, 59_313)):
        raise MemoryAnalysisError("locked memory replication seeds changed")
    conditions_raw = payload["conditions"]
    if not isinstance(conditions_raw, list) or not all(
        isinstance(condition, str) for condition in conditions_raw
    ):
        raise MemoryAnalysisError("locked memory conditions must be strings")
    try:
        conditions = tuple(MemoryCondition(condition) for condition in conditions_raw)
    except ValueError as error:
        raise MemoryAnalysisError("locked memory config contains an unknown condition") from error
    if conditions != tuple(MemoryCondition):
        raise MemoryAnalysisError("locked memory condition order changed")
    if payload["expected_runs"] != len(seeds) * len(conditions):
        raise MemoryAnalysisError("locked memory expected run count is inconsistent")
    if payload["model_contract"] != {
        "tokens": 8,
        "dimension": 48,
        "skill": "GATED_MEMORY",
        "query_is_bitwise_paired_across_opposite_targets": True,
        "memory_crosses_exactly_one_context_query_boundary": True,
        "memory_crosses_unrelated_batches": False,
    }:
        raise MemoryAnalysisError("locked memory model contract changed")

    canonical_config = asdict(MemoryPilotConfig())
    config_raw = payload["pilot_config"]
    if not isinstance(config_raw, dict) or config_raw != canonical_config:
        raise MemoryAnalysisError("locked memory pilot config is not canonical")
    pilot_config_sha256 = _sha256(
        payload["pilot_config_sha256"], "memory pilot config"
    )
    if state_sha256(config_raw) != pilot_config_sha256:
        raise MemoryAnalysisError("locked memory pilot config hash mismatch")
    pilot_config = MemoryPilotConfig(**cast(dict[str, Any], config_raw))

    expected_primary_contrasts = [
        {
            "left": "EPISODIC",
            "right": control.value,
            "metrics": ["acquisition_auc", "frozen_accuracy"],
        }
        for control in (
            MemoryCondition.STATELESS,
            MemoryCondition.SHUFFLED_STATE,
            MemoryCondition.NO_MEMORY,
        )
    ]
    if payload["primary_contrasts"] != expected_primary_contrasts:
        raise MemoryAnalysisError("locked memory primary contrasts changed")
    if payload["inheritance_endpoint"] != {
        "condition": "EPISODIC",
        "metric": "recovery.paired_auc_delta",
        "contrast": "INHERITED_GENOME_MINUS_RESET_GENOME",
    }:
        raise MemoryAnalysisError("locked memory inheritance endpoint changed")

    analysis = payload["analysis"]
    if not isinstance(analysis, dict) or set(analysis) != {
        "statistical_unit",
        "pairing",
        "bootstrap",
        "bootstrap_replicates",
        "bootstrap_seed",
        "null_imputation",
        "expected_seed_manifest_required",
    }:
        raise MemoryAnalysisError("locked memory analysis contract is invalid")
    if (
        analysis["statistical_unit"] != "SEED"
        or analysis["pairing"] != "WITHIN_SEED_ACROSS_ALL_FOUR_CONDITIONS"
        or analysis["bootstrap"] != "PAIRED_SEED_PERCENTILE"
        or analysis["null_imputation"] is not False
        or analysis["expected_seed_manifest_required"] is not True
    ):
        raise MemoryAnalysisError("locked memory analysis semantics changed")
    bootstrap_replicates = analysis["bootstrap_replicates"]
    bootstrap_seed = analysis["bootstrap_seed"]
    if (
        isinstance(bootstrap_replicates, bool)
        or not isinstance(bootstrap_replicates, int)
        or bootstrap_replicates < 100
        or isinstance(bootstrap_seed, bool)
        or not isinstance(bootstrap_seed, int)
        or bootstrap_seed < 0
    ):
        raise MemoryAnalysisError("locked memory bootstrap settings are invalid")

    gate = payload["decision_gate"]
    required_gate_flags = (
        "episodic_minus_each_control_ci95_lower_above_zero_for_frozen_accuracy",
        "episodic_recovery_inherited_minus_reset_ci95_lower_above_zero",
        "frozen_state_hash_invariant_for_every_run",
        "no_nonfinite_or_missing_runs",
    )
    if not isinstance(gate, dict) or any(gate.get(name) is not True for name in required_gate_flags):
        raise MemoryAnalysisError("locked memory decision gate changed")
    gate_scope = gate.get("scope_if_passed")
    if not isinstance(gate_scope, str) or not gate_scope:
        raise MemoryAnalysisError("locked memory decision gate scope is invalid")

    execution = payload["execution"]
    if not isinstance(execution, dict) or set(execution) != {
        "device",
        "parallel_workers",
        "mamba_environment",
        "source_must_remain_unchanged_during_campaign",
        "project_snapshot_required",
        "overwrite_allowed",
    }:
        raise MemoryAnalysisError("locked memory execution contract is invalid")
    device = execution["device"]
    workers = execution["parallel_workers"]
    environment = execution["mamba_environment"]
    if (
        device != "cuda"
        or isinstance(workers, bool)
        or not isinstance(workers, int)
        or not 1 <= workers <= len(seeds)
        or environment != "ml-repro-pytorch"
        or execution["source_must_remain_unchanged_during_campaign"] is not True
        or execution["project_snapshot_required"] is not True
        or execution["overwrite_allowed"] is not False
    ):
        raise MemoryAnalysisError("locked memory execution settings changed")

    snapshot_contract = payload["project_snapshot"]
    if not isinstance(snapshot_contract, dict) or snapshot_contract != {
        "path": MEMORY_SNAPSHOT_RELATIVE_PATH,
        "schema": SNAPSHOT_SCHEMA,
        "required_before_campaign": True,
        "verify_before_and_after": True,
    }:
        raise MemoryAnalysisError("locked memory project snapshot contract changed")
    if payload["prohibited_changes_after_lock"] != [
        "MODEL_ARCHITECTURE",
        "DATA_GENERATOR",
        "OPTIMIZER",
        "LEARNING_RATES",
        "UPDATES",
        "CONDITIONS",
        "SEEDS",
        "PRIMARY_METRICS",
        "ANALYSIS",
    ]:
        raise MemoryAnalysisError("locked memory prohibited-change registry changed")
    root = resolved.parent.parent if project_root is None else project_root.resolve()
    snapshot_path = (root / MEMORY_SNAPSHOT_RELATIVE_PATH).resolve()
    try:
        snapshot_path.relative_to(root)
    except ValueError as error:
        raise MemoryAnalysisError("memory snapshot escaped the project root") from error
    snapshot_tree_sha256: str | None = None
    if verify_snapshot:
        try:
            snapshot = load_project_snapshot(snapshot_path)
            if snapshot.project != root.name:
                raise MemoryAnalysisError("memory snapshot project name mismatch")
            if snapshot.excluded_paths != (MEMORY_SNAPSHOT_RELATIVE_PATH,):
                raise MemoryAnalysisError("memory snapshot must exclude only itself")
            verify_project_snapshot(root, snapshot)
        except (OSError, ValueError) as error:
            if isinstance(error, MemoryAnalysisError):
                raise
            raise MemoryAnalysisError("memory project snapshot verification failed") from error
        snapshot_tree_sha256 = snapshot.tree_sha256

    return LockedMemoryDesign(
        path=resolved,
        manifest_file_sha256=_file_sha256(resolved),
        manifest_payload_sha256=stored_manifest_hash,
        seeds=seeds,
        conditions=conditions,
        pilot_config=pilot_config,
        pilot_config_payload=cast(dict[str, Any], dict(config_raw)),
        pilot_config_sha256=pilot_config_sha256,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        device=cast(str, device),
        parallel_workers=workers,
        mamba_environment=cast(str, environment),
        snapshot_path=snapshot_path,
        snapshot_tree_sha256=snapshot_tree_sha256,
        gate_scope_if_passed=gate_scope,
    )


def _load(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MemoryAnalysisError(f"invalid memory artifact {path}: {error}") from error
    if not isinstance(raw, dict):
        raise MemoryAnalysisError(f"memory artifact must be an object: {path}")
    payload = cast(dict[str, Any], raw)
    stored = payload.get("artifact_payload_sha256")
    if not isinstance(stored, str):
        raise MemoryAnalysisError(f"memory artifact has no payload hash: {path}")
    without_hash = dict(payload)
    del without_hash["artifact_payload_sha256"]
    if _canonical_hash(without_hash) != stored:
        raise MemoryAnalysisError(f"memory artifact hash mismatch: {path}")
    if payload.get("schema_version") != MEMORY_ARTIFACT_SCHEMA:
        raise MemoryAnalysisError(f"unsupported memory artifact schema: {path}")
    if (
        payload.get("status") != "RETROSPECTIVE_MECHANISTIC_DISCOVERY"
        or payload.get("confirmatory_claims_allowed") is not False
        or payload.get("external_suite_accessed") is not False
    ):
        raise MemoryAnalysisError(f"invalid memory evidence flags: {path}")
    if payload.get("frozen_state_sha256_before") != payload.get(
        "frozen_state_sha256_after"
    ):
        raise MemoryAnalysisError(f"frozen memory evaluation mutated state: {path}")
    _sha256(payload.get("config_sha256"), "memory artifact config")
    _sha256(payload.get("source_sha256"), "memory artifact source")
    recovery = payload.get("recovery")
    if not isinstance(recovery, dict):
        raise MemoryAnalysisError(f"memory artifact has no recovery object: {path}")
    inherited = _number(recovery.get("inherited_auc"), "recovery.inherited_auc")
    reset = _number(recovery.get("reset_auc"), "recovery.reset_auc")
    paired_delta = _number(recovery.get("paired_auc_delta"), "recovery.paired_auc_delta")
    if not math.isclose(paired_delta, inherited - reset, rel_tol=1e-9, abs_tol=1e-9):
        raise MemoryAnalysisError(f"memory recovery delta is not reconstructible: {path}")
    return payload


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemoryAnalysisError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise MemoryAnalysisError(f"{label} must be finite")
    return result


def _metric(payload: Mapping[str, Any], name: str) -> float:
    if name.startswith("recovery."):
        recovery = payload.get("recovery")
        if not isinstance(recovery, dict):
            raise MemoryAnalysisError("recovery must be an object")
        return _number(recovery.get(name.split(".", 1)[1]), name)
    return _number(payload.get(name), name)


def _summary(values: Sequence[float]) -> dict[str, object]:
    if not values:
        raise MemoryAnalysisError("cannot summarize an empty metric")
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
        "positive_fraction": sum(value > 0.0 for value in values) / len(values),
        "values": list(values),
    }


def _paired_summary(
    differences: Sequence[float],
    *,
    bootstrap_replicates: int,
    generator: np.random.Generator,
) -> dict[str, object]:
    summary = _summary(differences)
    values = np.asarray(differences, dtype=np.float64)
    draws = generator.choice(
        values,
        size=(bootstrap_replicates, len(values)),
        replace=True,
    ).mean(axis=1)
    summary.update(
        {
            "ci95_low": float(np.percentile(draws, 2.5)),
            "ci95_high": float(np.percentile(draws, 97.5)),
            "status": "ESTIMATED" if len(values) >= 6 else "PILOT_UNDERPOWERED",
            "paired_by": "SEED",
            "null_imputed": False,
        }
    )
    return summary


def _bootstrap_generator(base_seed: int, label: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def analyze_memory_pilots(
    root: Path,
    *,
    output_path: Path | None = None,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 5_912_031,
    expected_seeds: Sequence[int] | None = None,
    locked_design: LockedMemoryDesign | None = None,
) -> dict[str, Any]:
    if bootstrap_replicates < 100:
        raise ValueError("memory bootstrap requires at least 100 replicates")
    if locked_design is not None:
        if expected_seeds is not None and tuple(expected_seeds) != locked_design.seeds:
            raise ValueError("expected seeds cannot override the locked memory manifest")
        if (
            bootstrap_replicates != locked_design.bootstrap_replicates
            or bootstrap_seed != locked_design.bootstrap_seed
        ):
            raise ValueError("bootstrap settings cannot override the locked memory manifest")
        expected_seeds = locked_design.seeds
    paths = tuple(sorted(root.resolve().glob("seed_*__*.json")))
    if not paths:
        raise MemoryAnalysisError(f"no memory pilot artifacts under {root.resolve()}")
    runs = [_load(path) for path in paths]
    expected_conditions = tuple(condition.value for condition in MemoryCondition)
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for payload in runs:
        seed = payload.get("seed")
        condition = payload.get("condition")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise MemoryAnalysisError("memory seed must be a non-negative integer")
        if condition not in expected_conditions:
            raise MemoryAnalysisError(f"unknown memory condition {condition}")
        key = (seed, cast(str, condition))
        if key in by_key:
            raise MemoryAnalysisError(f"duplicate memory run {key}")
        by_key[key] = payload
    seeds = tuple(sorted({seed for seed, _ in by_key}))
    locked_seeds: tuple[int, ...] | None = None
    if expected_seeds is not None:
        locked_seeds = tuple(expected_seeds)
        if (
            not locked_seeds
            or tuple(sorted(set(locked_seeds))) != locked_seeds
            or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in locked_seeds)
        ):
            raise ValueError("expected memory seeds must be sorted, unique non-negative integers")
        if seeds != locked_seeds:
            raise MemoryAnalysisError(
                f"memory seeds differ from locked design; expected={locked_seeds}, observed={seeds}"
            )
    expected = {(seed, condition) for seed in seeds for condition in expected_conditions}
    if set(by_key) != expected:
        raise MemoryAnalysisError(
            f"memory design is incomplete; missing={sorted(expected - set(by_key))}"
        )
    source_hashes = {
        _sha256(payload.get("source_sha256"), "memory artifact source") for payload in runs
    }
    config_hashes = {
        _sha256(payload.get("config_sha256"), "memory artifact config") for payload in runs
    }
    if len(source_hashes) != 1 or len(config_hashes) != 1:
        raise MemoryAnalysisError("memory runs do not share one source/config snapshot")
    if locked_design is not None:
        if config_hashes != {locked_design.pilot_config_sha256}:
            raise MemoryAnalysisError("memory runs differ from the locked pilot config hash")
        if any(payload.get("config") != locked_design.pilot_config_payload for payload in runs):
            raise MemoryAnalysisError("memory runs differ from the locked pilot config")
    datasets_by_seed: dict[str, object] = {}
    for seed in seeds:
        dataset_payloads = [by_key[(seed, condition)].get("datasets") for condition in expected_conditions]
        canonical = {_canonical_hash(item) for item in dataset_payloads}
        if len(canonical) != 1:
            raise MemoryAnalysisError(f"memory datasets are not paired within seed {seed}")
        datasets_by_seed[str(seed)] = dataset_payloads[0]

    summaries: dict[str, object] = {}
    for condition in expected_conditions:
        summaries[condition] = {
            metric: _summary([_metric(by_key[(seed, condition)], metric) for seed in seeds])
            for metric in _METRICS
        }
    contrasts: dict[str, object] = {}
    for control in expected_conditions:
        if control == MemoryCondition.EPISODIC.value:
            continue
        contrast_name = f"EPISODIC_MINUS_{control}"
        contrasts[contrast_name] = {
            metric: _paired_summary(
                [
                    _metric(by_key[(seed, MemoryCondition.EPISODIC.value)], metric)
                    - _metric(by_key[(seed, control)], metric)
                    for seed in seeds
                ],
                bootstrap_replicates=bootstrap_replicates,
                generator=_bootstrap_generator(
                    bootstrap_seed, f"{contrast_name}:{metric}"
                ),
            )
            for metric in _METRICS
        }
    inheritance_differences = [
        _metric(
            by_key[(seed, MemoryCondition.EPISODIC.value)],
            "recovery.paired_auc_delta",
        )
        for seed in seeds
    ]
    inheritance_summary = _paired_summary(
        inheritance_differences,
        bootstrap_replicates=bootstrap_replicates,
        generator=_bootstrap_generator(
            bootstrap_seed,
            "EPISODIC:INHERITED_GENOME_MINUS_RESET_GENOME:recovery.paired_auc_delta",
        ),
    )
    frozen_lower_bounds = {
        control: cast(
            dict[str, Any],
            cast(dict[str, Any], contrasts[f"EPISODIC_MINUS_{control}"])[
                "frozen_accuracy"
            ],
        )["ci95_low"]
        for control in expected_conditions
        if control != MemoryCondition.EPISODIC.value
    }
    summaries_supported = inheritance_summary["status"] == "ESTIMATED" and all(
        cast(
            dict[str, Any],
            cast(dict[str, Any], contrasts[f"EPISODIC_MINUS_{control}"])[
                "frozen_accuracy"
            ],
        )["status"]
        == "ESTIMATED"
        for control in expected_conditions
        if control != MemoryCondition.EPISODIC.value
    )
    frozen_gate_passed = all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0.0
        for value in frozen_lower_bounds.values()
    )
    inheritance_gate_passed = cast(float, inheritance_summary["ci95_low"]) > 0.0
    criteria_passed = (
        frozen_gate_passed
        and inheritance_gate_passed
        and summaries_supported
    )
    gate_status = (
        "UNDERPOWERED"
        if not summaries_supported
        else ("PASSED" if criteria_passed else "FAILED")
    )
    gate_scope = (
        locked_design.gate_scope_if_passed
        if locked_design is not None
        else "CROSS_CALL_MEMORY_MECHANISM_REPLICATED_IN_SYNTHETIC_DISCOVERY_ONLY"
    )
    analysis_payload: dict[str, Any] = {
        "schema_version": MEMORY_ANALYSIS_SCHEMA,
        "phase": "5-SOL.1",
        "status": "RETROSPECTIVE_MECHANISTIC_DISCOVERY_ANALYSIS",
        "design_status": (
            "LOCKED_MANIFEST_AND_PROJECT_SNAPSHOT_COMPLETE"
            if locked_design is not None and locked_design.snapshot_tree_sha256 is not None
            else "LOCKED_EXPECTED_SEEDS_COMPLETE"
            if locked_seeds is not None
            else "OBSERVED_SEED_GRID_ONLY"
        ),
        "design_completeness_established": locked_seeds is not None,
        "results_observed": True,
        "confirmatory_claims_allowed": False,
        "causal_claims_allowed": False,
        "statistical_unit": "SEED",
        "seeds": list(seeds),
        "expected_seeds": None if locked_seeds is None else list(locked_seeds),
        "conditions": list(expected_conditions),
        "observed_runs": len(runs),
        "expected_runs": len(expected),
        "source_sha256": next(iter(source_hashes)),
        "config_sha256": next(iter(config_hashes)),
        "datasets_by_seed": datasets_by_seed,
        "condition_summaries": summaries,
        "paired_contrasts": contrasts,
        "inheritance_contrast": {
            "condition": MemoryCondition.EPISODIC.value,
            "metric": "recovery.paired_auc_delta",
            "contrast": "INHERITED_GENOME_MINUS_RESET_GENOME",
            "summary": inheritance_summary,
        },
        "decision_gate": {
            "status": gate_status,
            "all_criteria_passed": criteria_passed,
            "minimum_seeds": _MEMORY_GATE_MINIMUM_SEEDS,
            "criteria": {
                "episodic_minus_each_control_ci95_lower_above_zero_for_frozen_accuracy": {
                    "passed": frozen_gate_passed and summaries_supported,
                    "ci95_lower_by_control": frozen_lower_bounds,
                },
                "episodic_recovery_inherited_minus_reset_ci95_lower_above_zero": {
                    "passed": inheritance_gate_passed and summaries_supported,
                    "ci95_lower": inheritance_summary["ci95_low"],
                },
                "frozen_state_hash_invariant_for_every_run": {"passed": True},
                "no_nonfinite_or_missing_runs": {"passed": True},
                "bootstrap_estimates_supported": {"passed": summaries_supported},
            },
            "scope_if_passed": gate_scope,
            "confirmatory_claims_allowed": False,
        },
        "bootstrap": {
            "method": "PAIRED_SEED_PERCENTILE",
            "replicates": bootstrap_replicates,
            "seed": bootstrap_seed,
            "deterministic_subseed_per_contrast_metric": True,
        },
        "locked_provenance": (
            None
            if locked_design is None
            else {
                "manifest_path": str(locked_design.path),
                "manifest_file_sha256": locked_design.manifest_file_sha256,
                "manifest_payload_sha256": locked_design.manifest_payload_sha256,
                "project_snapshot_path": str(locked_design.snapshot_path),
                "project_snapshot_tree_sha256": locked_design.snapshot_tree_sha256,
            }
        ),
        "flags": [
            "RETROSPECTIVE_MECHANISTIC_DISCOVERY",
            "QUERY_BITWISE_PAIRED",
            "NO_EXTERNAL_DATA",
            "NOT_CONFIRMATORY",
        ],
    }
    analysis_payload["analysis_payload_sha256"] = _canonical_hash(analysis_payload)
    if output_path is not None:
        write_json_atomic(output_path, analysis_payload)
    return analysis_payload
