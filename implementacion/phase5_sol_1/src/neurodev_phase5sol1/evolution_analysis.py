"""Strict, seed-paired analysis for SOL.1-C evolution-pilot artifacts.

The analysis is deliberately descriptive.  It requires all five conditions for every
observed seed, but it only calls a campaign complete when an explicit ``expected_seeds``
manifest is supplied and matched exactly.  Missing measurements remain null and are never
replaced with zero.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, TypeAlias, cast

from .evolution_pilot import (
    EVOLUTION_PILOT_SCHEMA,
    EvolutionCondition,
    load_evolution_pilot,
)

EVOLUTION_ANALYSIS_SCHEMA: Final = "phase5-sol1-c-evolution-analysis-v1"
ANALYSIS_PHASE: Final = "5-SOL.1-C-EVOLUTION-ANALYSIS"
ANALYSIS_SCOPE: Final = "RETROSPECTIVE_CONTAMINATED_DESCRIPTIVE_ANALYSIS"
MINIMUM_INFERENTIAL_PAIRS: Final = 6

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]

_METRICS: Final = (
    "commits",
    "final_dna_changed",
    "mean_adaptation_auc_delta",
    "mean_retention_delta",
    "maximum_damage",
    "frozen_macro_score",
    "recovery_inherited_macro_auc",
    "recovery_reset_macro_auc",
    "recovery_advantage",
    "mean_active_parameter_delta",
    "mean_training_mac_delta_proxy",
    "maximum_candidate_active_parameters",
    "maximum_candidate_resident_parameters",
    "maximum_candidate_training_macs_proxy",
    "acquisition_training_macs_proxy",
    "acquisition_probe_batch_evaluations",
    "acquisition_optimizer_updates",
    "candidate_evaluations",
    "search_units",
    "wall_seconds",
    "peak_vram_bytes",
)


def _canonical_json(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_sha256(value: JsonValue) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _mapping(container: Mapping[str, object], key: str) -> dict[str, object]:
    if key not in container:
        raise ValueError(f"missing required object: {key}")
    value = container[key]
    if not isinstance(value, dict):
        raise TypeError(f"{key} must be an object")
    return cast(dict[str, object], value)


def _sequence(container: Mapping[str, object], key: str) -> list[object]:
    if key not in container:
        raise ValueError(f"missing required array: {key}")
    value = container[key]
    if not isinstance(value, list):
        raise TypeError(f"{key} must be an array")
    return cast(list[object], value)


def _nullable_number(container: Mapping[str, object], key: str) -> float | None:
    if key not in container:
        raise ValueError(f"missing required measurement: {key}")
    value = container[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{key} must be numeric or null")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be finite or null")
    return result


def _maximum_nested_number(
    rows: Sequence[object], object_key: str, measurement_key: str
) -> float | None:
    values: list[float] = []
    for raw in rows:
        if not isinstance(raw, dict):
            raise TypeError("paired evaluations must contain objects")
        nested = _mapping(cast(dict[str, object], raw), object_key)
        value = _nullable_number(nested, measurement_key)
        if value is None:
            return None
        values.append(value)
    if not values:
        raise ValueError("paired evaluations cannot be empty")
    return max(values)


def _metric_row(payload: Mapping[str, object]) -> dict[str, float | None]:
    acquisition = _mapping(payload, "acquisition")
    frozen = _mapping(payload, "frozen_inference")
    recovery = _mapping(payload, "fresh_body_recovery")
    inherited = _mapping(recovery, "inherited")
    reset = _mapping(recovery, "reset")
    resources = _mapping(payload, "resources")
    pairs = _sequence(acquisition, "paired_evaluations")
    initial_dna = _require_sha256(payload.get("initial_dna_sha256"), "initial DNA")
    final_dna = _require_sha256(payload.get("final_dna_sha256"), "final DNA")
    return {
        "commits": _nullable_number(acquisition, "commits"),
        "final_dna_changed": float(initial_dna != final_dna),
        "mean_adaptation_auc_delta": _nullable_number(acquisition, "mean_adaptation_auc_delta"),
        "mean_retention_delta": _nullable_number(acquisition, "mean_retention_delta"),
        "maximum_damage": _nullable_number(acquisition, "maximum_damage"),
        "frozen_macro_score": _nullable_number(frozen, "macro_score"),
        "recovery_inherited_macro_auc": _nullable_number(inherited, "macro_auc"),
        "recovery_reset_macro_auc": _nullable_number(reset, "macro_auc"),
        "recovery_advantage": _nullable_number(recovery, "macro_auc_delta_inherited_minus_reset"),
        "mean_active_parameter_delta": _nullable_number(acquisition, "mean_active_parameter_delta"),
        "mean_training_mac_delta_proxy": _nullable_number(
            acquisition, "mean_training_mac_delta_proxy"
        ),
        "maximum_candidate_active_parameters": _maximum_nested_number(
            pairs, "candidate", "active_parameters"
        ),
        "maximum_candidate_resident_parameters": _maximum_nested_number(
            pairs, "candidate", "resident_parameters"
        ),
        "maximum_candidate_training_macs_proxy": _maximum_nested_number(
            pairs, "candidate", "training_macs_proxy"
        ),
        "acquisition_training_macs_proxy": _nullable_number(
            resources, "acquisition_training_macs_proxy"
        ),
        "acquisition_probe_batch_evaluations": _nullable_number(
            resources, "acquisition_probe_batch_evaluations"
        ),
        "acquisition_optimizer_updates": _nullable_number(
            resources, "acquisition_optimizer_updates"
        ),
        "candidate_evaluations": _nullable_number(resources, "candidate_evaluations"),
        "search_units": _nullable_number(resources, "search_units"),
        "wall_seconds": _nullable_number(resources, "wall_seconds"),
        "peak_vram_bytes": _nullable_number(resources, "peak_vram_bytes"),
    }


def _descriptive(values_by_seed: Mapping[int, float | None]) -> dict[str, JsonValue]:
    available = [value for _, value in sorted(values_by_seed.items()) if value is not None]
    missing = [seed for seed, value in sorted(values_by_seed.items()) if value is None]
    return {
        "by_seed": {str(seed): values_by_seed[seed] for seed in sorted(values_by_seed)},
        "n_total": len(values_by_seed),
        "n_available": len(available),
        "missing_seeds": cast(list[JsonValue], missing),
        "mean": statistics.fmean(available) if available else None,
        "sample_standard_deviation": statistics.stdev(available) if len(available) >= 2 else None,
        "median": statistics.median(available) if available else None,
        "minimum": min(available) if available else None,
        "maximum": max(available) if available else None,
        "nulls_imputed": False,
    }


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires values")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _bootstrap_seed(base_seed: int, control: EvolutionCondition, metric: str) -> int:
    material = f"{base_seed}:{control.value}:{metric}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _paired_delta(
    evolved: Mapping[int, float | None],
    control: Mapping[int, float | None],
    *,
    control_condition: EvolutionCondition,
    metric: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, JsonValue]:
    if set(evolved) != set(control):
        raise ValueError("paired conditions do not contain the same seeds")
    by_seed: dict[int, float | None] = {}
    for seed in sorted(evolved):
        left = evolved[seed]
        right = control[seed]
        by_seed[seed] = None if left is None or right is None else left - right
    values = [value for value in by_seed.values() if value is not None]
    effective_seed = _bootstrap_seed(bootstrap_seed, control_condition, metric)
    lower: float | None = None
    upper: float | None = None
    if values:
        generator = random.Random(effective_seed)
        means = sorted(
            statistics.fmean(generator.choice(values) for _ in range(len(values)))
            for _ in range(bootstrap_samples)
        )
        lower = _percentile(means, 0.025)
        upper = _percentile(means, 0.975)
    n_available = len(values)
    underpowered = n_available < MINIMUM_INFERENTIAL_PAIRS
    return {
        "estimand": f"EVOLVED_MINUS_{control_condition.value}",
        "metric": metric,
        "delta_by_seed": {str(seed): by_seed[seed] for seed in sorted(by_seed)},
        "n_total_pairs": len(by_seed),
        "n_available_pairs": n_available,
        "missing_pairs": [seed for seed, value in by_seed.items() if value is None],
        "mean_delta": statistics.fmean(values) if values else None,
        "median_delta": statistics.median(values) if values else None,
        "bootstrap_mean_ci_95": {"lower": lower, "upper": upper},
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": effective_seed,
        "bootstrap_method": "SEED_PAIRED_NONPARAMETRIC_PERCENTILE_OF_MEAN",
        "underpowered": underpowered,
        "inferential_status": (
            "UNDERPOWERED_DESCRIPTIVE_ONLY" if underpowered else "EXPLORATORY_DESCRIPTIVE_BOOTSTRAP"
        ),
        "nulls_imputed": False,
        "causal_interpretation_allowed": False,
        "superiority_claim_allowed": False,
    }


def _validated_expected_seeds(expected_seeds: Sequence[int] | None) -> tuple[int, ...] | None:
    if expected_seeds is None:
        return None
    values = tuple(expected_seeds)
    if not values:
        raise ValueError("expected_seeds cannot be empty")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in values):
        raise ValueError("expected_seeds must contain non-negative integers")
    if len(set(values)) != len(values):
        raise ValueError("expected_seeds cannot contain duplicates")
    return tuple(sorted(values))


def _logical_work(payload: Mapping[str, object]) -> tuple[float | None, ...]:
    resources = _mapping(payload, "resources")
    if resources.get("logical_work_equal_by_config") is not True:
        raise ValueError("pilot does not assert logical work equality by config")
    return tuple(
        _nullable_number(resources, key)
        for key in (
            "candidate_evaluations",
            "search_units",
            "twin_branches",
            "acquisition_optimizer_updates",
            "acquisition_probe_batch_evaluations",
        )
    )


def analyze_evolution_grid(
    artifact_paths: Sequence[Path],
    *,
    expected_seeds: Sequence[int] | None = None,
    bootstrap_samples: int = 5_000,
    bootstrap_seed: int = 51_501,
) -> dict[str, JsonValue]:
    """Load and summarize one exact five-condition grid per observed seed."""

    if isinstance(bootstrap_samples, bool) or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if isinstance(bootstrap_seed, bool) or bootstrap_seed < 0:
        raise ValueError("bootstrap_seed must be non-negative")
    paths = tuple(Path(path).resolve() for path in artifact_paths)
    if not paths:
        raise ValueError("at least one evolution-pilot artifact is required")
    if len(set(paths)) != len(paths):
        raise ValueError("artifact paths cannot contain duplicates")
    expected = _validated_expected_seeds(expected_seeds)
    analysis_source = Path(__file__).resolve()
    analysis_source_start = _file_sha256(analysis_source)

    grid: dict[tuple[int, EvolutionCondition], dict[str, object]] = {}
    file_hashes: dict[tuple[int, EvolutionCondition], tuple[Path, str]] = {}
    for path in paths:
        loaded = cast(dict[str, object], load_evolution_pilot(path))
        if loaded.get("schema_version") != EVOLUTION_PILOT_SCHEMA:
            raise ValueError("input is not an SOL.1-C evolution-pilot artifact")
        raw_seed = loaded.get("seed")
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            raise ValueError("pilot seed must be a non-negative integer")
        raw_condition = loaded.get("condition")
        if not isinstance(raw_condition, str):
            raise TypeError("pilot condition must be a string")
        try:
            condition = EvolutionCondition(raw_condition)
        except ValueError as error:
            raise ValueError(f"unknown evolution condition: {raw_condition}") from error
        key = (raw_seed, condition)
        if key in grid:
            raise ValueError(f"duplicate seed/condition artifact: {raw_seed}/{condition.value}")
        grid[key] = loaded
        file_hashes[key] = (path, _file_sha256(path))

    observed_seeds = tuple(sorted({seed for seed, _ in grid}))
    all_conditions = frozenset(EvolutionCondition)
    for seed in observed_seeds:
        found = {condition for found_seed, condition in grid if found_seed == seed}
        if found != all_conditions:
            missing = sorted(condition.value for condition in all_conditions - found)
            extra = sorted(condition.value for condition in found - all_conditions)
            raise ValueError(
                f"seed {seed} does not have the exact five-condition grid; "
                f"missing={missing}, extra={extra}"
            )
    if expected is not None and observed_seeds != expected:
        expected_missing_seeds = sorted(set(expected) - set(observed_seeds))
        unexpected_seeds = sorted(set(observed_seeds) - set(expected))
        raise ValueError(
            "expected seed manifest mismatch; "
            f"missing={expected_missing_seeds}, unexpected={unexpected_seeds}"
        )

    global_config_hashes: set[str] = set()
    global_source_hashes: set[str] = set()
    arena_by_seed: dict[int, str] = {}
    matched_design_by_seed: dict[int, str] = {}
    for seed in observed_seeds:
        seed_config_hashes: set[str] = set()
        seed_source_hashes: set[str] = set()
        seed_arena_hashes: set[str] = set()
        seed_design_hashes: set[str] = set()
        seed_logical_work: set[tuple[float | None, ...]] = set()
        for condition in EvolutionCondition:
            payload = grid[(seed, condition)]
            config = _mapping(payload, "config")
            config_hash = _require_sha256(payload.get("config_sha256"), "config")
            if _json_sha256(cast(dict[str, JsonValue], config)) != config_hash:
                raise ValueError("pilot config hash is not reconstructible")
            source_start = _require_sha256(payload.get("source_sha256_start"), "source start")
            source_end = _require_sha256(payload.get("source_sha256_end"), "source end")
            if source_start != source_end:
                raise ValueError("pilot source changed during execution")
            arena = _mapping(payload, "arena_sha256")
            arena_hash = _json_sha256(cast(dict[str, JsonValue], arena))
            design_hash = _require_sha256(payload.get("matched_design_sha256"), "matched design")
            seed_config_hashes.add(config_hash)
            seed_source_hashes.add(source_start)
            seed_arena_hashes.add(arena_hash)
            seed_design_hashes.add(design_hash)
            seed_logical_work.add(_logical_work(payload))
        if len(seed_config_hashes) != 1:
            raise ValueError(f"seed {seed} conditions are not config-paired")
        if len(seed_source_hashes) != 1:
            raise ValueError(f"seed {seed} conditions are not source-paired")
        if len(seed_arena_hashes) != 1:
            raise ValueError(f"seed {seed} conditions are not arena-paired")
        if len(seed_design_hashes) != 1:
            raise ValueError(f"seed {seed} conditions are not design-paired")
        if len(seed_logical_work) != 1:
            raise ValueError(f"seed {seed} conditions do not have equal logical work")
        global_config_hashes.update(seed_config_hashes)
        global_source_hashes.update(seed_source_hashes)
        arena_by_seed[seed] = next(iter(seed_arena_hashes))
        matched_design_by_seed[seed] = next(iter(seed_design_hashes))
    if len(global_config_hashes) != 1:
        raise ValueError("seeds do not share one analysis config")
    if len(global_source_hashes) != 1:
        raise ValueError("seeds do not share one pilot source snapshot")

    rows: dict[EvolutionCondition, dict[int, dict[str, float | None]]] = {
        condition: {} for condition in EvolutionCondition
    }
    for seed in observed_seeds:
        for condition in EvolutionCondition:
            rows[condition][seed] = _metric_row(grid[(seed, condition)])

    condition_summaries: dict[str, JsonValue] = {}
    for condition in EvolutionCondition:
        metrics = {
            metric: _descriptive({seed: rows[condition][seed][metric] for seed in observed_seeds})
            for metric in _METRICS
        }
        final_hashes = {
            seed: _require_sha256(grid[(seed, condition)].get("final_dna_sha256"), "final DNA")
            for seed in observed_seeds
        }
        initial_hashes = {
            seed: _require_sha256(grid[(seed, condition)].get("initial_dna_sha256"), "initial DNA")
            for seed in observed_seeds
        }
        unique_final = sorted(set(final_hashes.values()))
        condition_summaries[condition.value] = {
            "seeds": list(observed_seeds),
            "metrics": cast(dict[str, JsonValue], metrics),
            "dna_diversity": {
                "final_dna_sha256_by_seed": {
                    str(seed): final_hashes[seed] for seed in observed_seeds
                },
                "unique_final_dna_sha256": cast(list[JsonValue], unique_final),
                "unique_final_dna_count": len(unique_final),
                "unique_final_dna_fraction": len(unique_final) / len(observed_seeds),
                "changed_from_initial_count": sum(
                    final_hashes[seed] != initial_hashes[seed] for seed in observed_seeds
                ),
            },
            "underpowered": len(observed_seeds) < MINIMUM_INFERENTIAL_PAIRS,
        }

    comparisons: dict[str, JsonValue] = {}
    evolved_rows = rows[EvolutionCondition.EVOLVED]
    for control in EvolutionCondition:
        if control is EvolutionCondition.EVOLVED:
            continue
        metric_payloads = {
            metric: _paired_delta(
                {seed: evolved_rows[seed][metric] for seed in observed_seeds},
                {seed: rows[control][seed][metric] for seed in observed_seeds},
                control_condition=control,
                metric=metric,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            )
            for metric in _METRICS
        }
        comparisons[control.value] = {
            "estimand": f"EVOLVED_MINUS_{control.value}",
            "seed_paired": True,
            "metrics": cast(dict[str, JsonValue], metric_payloads),
            "causal_interpretation_allowed": False,
            "superiority_claim_allowed": False,
        }

    input_manifest: list[JsonValue] = []
    for seed in observed_seeds:
        for condition in EvolutionCondition:
            input_payload = grid[(seed, condition)]
            path, file_hash = file_hashes[(seed, condition)]
            input_manifest.append(
                {
                    "seed": seed,
                    "condition": condition.value,
                    "path": str(path),
                    "file_sha256": file_hash,
                    "artifact_payload_sha256": _require_sha256(
                        input_payload.get("artifact_payload_sha256"), "artifact payload"
                    ),
                }
            )

    analysis_source_end = _file_sha256(analysis_source)
    if analysis_source_start != analysis_source_end:
        raise RuntimeError("evolution analysis source changed during execution")
    result: dict[str, JsonValue] = {
        "schema_version": EVOLUTION_ANALYSIS_SCHEMA,
        "phase": ANALYSIS_PHASE,
        "analysis_scope": ANALYSIS_SCOPE,
        "technical_status": "PASS",
        "results_observed": True,
        "external_suite_accessed": False,
        "campaign_claims_allowed": False,
        "confirmatory_claims_allowed": False,
        "causal_claims_allowed": False,
        "superiority_claims_allowed": False,
        "equal_compute_claims_allowed": False,
        "observed_seeds": list(observed_seeds),
        "expected_seeds": None if expected is None else list(expected),
        "observed_grid_integrity": "ALL_FIVE_CONDITIONS_PRESENT_PER_OBSERVED_SEED",
        "campaign_completeness_assessed": expected is not None,
        "campaign_complete": True if expected is not None else None,
        "completeness_status": (
            "EXPECTED_SEED_MANIFEST_EXACTLY_MATCHED"
            if expected is not None
            else "NOT_ASSESSED_WITHOUT_EXPECTED_SEEDS"
        ),
        "condition_order": [condition.value for condition in EvolutionCondition],
        "config_sha256": next(iter(global_config_hashes)),
        "pilot_source_sha256": next(iter(global_source_hashes)),
        "analysis_source_sha256_start": analysis_source_start,
        "analysis_source_sha256_end": analysis_source_end,
        "arena_sha256_by_seed": {str(seed): arena_by_seed[seed] for seed in observed_seeds},
        "matched_design_sha256_by_seed": {
            str(seed): matched_design_by_seed[seed] for seed in observed_seeds
        },
        "bootstrap": {
            "samples": bootstrap_samples,
            "base_seed": bootstrap_seed,
            "minimum_pairs_before_not_underpowered": MINIMUM_INFERENTIAL_PAIRS,
            "confirmatory": False,
        },
        "condition_summaries": condition_summaries,
        "paired_evolved_minus_controls": comparisons,
        "input_manifest": input_manifest,
        "input_grid_sha256": _json_sha256(input_manifest),
        "notes": [
            "This is a retrospective contaminated descriptive analysis, not confirmation.",
            "All deltas are paired by seed; missing measurements remain null.",
            "Bootstrap intervals are descriptive and do not authorize causal or superiority claims.",
            "Resource comparisons remain proxy-unmatched and are not equal-compute evidence.",
        ],
    }
    _canonical_json(result)
    result["analysis_payload_sha256"] = _json_sha256(result)
    return result


def write_evolution_analysis(
    destination: Path,
    artifact_paths: Sequence[Path],
    *,
    expected_seeds: Sequence[int] | None = None,
    bootstrap_samples: int = 5_000,
    bootstrap_seed: int = 51_501,
) -> tuple[Path, str]:
    """Atomically publish one immutable strict-JSON analysis artifact."""

    output = destination.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite evolution analysis: {output}")
    payload = analyze_evolution_grid(
        artifact_paths,
        expected_seeds=expected_seeds,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, output)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_descriptor = os.open(output.parent, directory_flags)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output, _file_sha256(output)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def load_evolution_analysis(path: Path) -> dict[str, JsonValue]:
    """Load and hash-validate one strict SOL.1-C evolution analysis."""

    raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(raw, dict):
        raise TypeError("evolution analysis artifact must be an object")
    payload = cast(dict[str, JsonValue], raw)
    if payload.get("schema_version") != EVOLUTION_ANALYSIS_SCHEMA:
        raise ValueError("unsupported evolution analysis schema")
    stored = _require_sha256(payload.get("analysis_payload_sha256"), "analysis payload")
    unhashed = dict(payload)
    del unhashed["analysis_payload_sha256"]
    if _json_sha256(unhashed) != stored:
        raise ValueError("evolution analysis payload hash mismatch")
    if (
        payload.get("analysis_scope") != ANALYSIS_SCOPE
        or payload.get("campaign_claims_allowed") is not False
        or payload.get("confirmatory_claims_allowed") is not False
        or payload.get("causal_claims_allowed") is not False
        or payload.get("superiority_claims_allowed") is not False
        or payload.get("equal_compute_claims_allowed") is not False
    ):
        raise ValueError("evolution analysis claim-scope flags are invalid")
    if payload.get("campaign_completeness_assessed") is False:
        if payload.get("campaign_complete") is not None:
            raise ValueError("campaign completeness was inferred without an expected manifest")
    elif payload.get("campaign_completeness_assessed") is True:
        if payload.get("campaign_complete") is not True:
            raise ValueError("assessed analysis did not match its expected seed manifest")
    else:
        raise ValueError("invalid campaign completeness assessment flag")
    return payload
