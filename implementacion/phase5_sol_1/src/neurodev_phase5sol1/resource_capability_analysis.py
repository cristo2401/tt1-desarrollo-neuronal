"""Strict paired analysis for the resource-matched SOL.1 capability pilot."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, TypeAlias, cast

import numpy as np
import torch
from torch import Tensor

from .arena import Capability, CapabilityDataset, DiscoverySplit
from .resource_capability_pilot import (
    RESOURCE_CAPABILITY_SCHEMA,
    ResourceCapabilityConfig,
    load_resource_capability_config,
    preflight_resource_capability,
)
from .resource_controls import ResourceControlKind

RESOURCE_CAPABILITY_ANALYSIS_SCHEMA: Final = "phase5-sol1-resource-capability-analysis-v1"
MINIMUM_SEEDS: Final = 6
LOCKED_BOOTSTRAP_REPLICATES: Final = 10_000
LOCKED_BOOTSTRAP_SEED: Final = 59_701_001
JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]

_OUTCOME_PATHS: Final = {
    "initial_accuracy": ("initial_probe", "accuracy"),
    "final_accuracy": ("final_probe", "accuracy"),
    "accuracy_delta": ("accuracy_delta",),
    "initial_loss": ("initial_probe", "loss"),
    "final_loss": ("final_probe", "loss"),
    "mean_training_loss": ("mean_training_loss",),
}
_DERIVED_OUTCOMES: Final = (
    "two_probe_accuracy_auc",
    "two_probe_loss_auc",
)
_ALL_OUTCOMES: Final = (*_OUTCOME_PATHS, *_DERIVED_OUTCOMES)
_RESOURCE_FIELDS: Final = (
    "resident_parameters",
    "active_parameters",
    "training_macs_total",
    "probe_macs_total",
    "total_macs",
)
_CONFIG_KEYS: Final = {
    "pairs_per_split",
    "batch_size",
    "optimizer_updates",
    "learning_rate",
    "weight_decay",
    "maximum_gradient_norm",
    "static_widths",
    "static_depths",
    "device",
}


class ResourceCapabilityAnalysisError(ValueError):
    """A resource artifact or paired design violated its locked contract."""


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ResourceCapabilityAnalysisError(f"{label} must be an object")
    return cast(dict[str, object], value)


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ResourceCapabilityAnalysisError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ResourceCapabilityAnalysisError(f"{label} must be finite")
    return result


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ResourceCapabilityAnalysisError(f"{label} must be an integer")
    return value


def _sha256_string(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ResourceCapabilityAnalysisError(f"{label} must be a lowercase SHA-256")
    return value


def _nested_number(container: Mapping[str, object], path: Sequence[str], label: str) -> float:
    current: object = container
    for component in path[:-1]:
        current = _mapping(current, label).get(component)
    return _number(_mapping(current, label).get(path[-1]), label)


def _config_from_payload(value: object) -> ResourceCapabilityConfig:
    payload = _mapping(value, "resource artifact config")
    if set(payload) != _CONFIG_KEYS:
        raise ResourceCapabilityAnalysisError("resource artifact config keys mismatch")
    widths = payload["static_widths"]
    depths = payload["static_depths"]
    if not isinstance(widths, list) or not isinstance(depths, list):
        raise ResourceCapabilityAnalysisError("resource static grid must use lists")
    device = payload["device"]
    if not isinstance(device, str):
        raise ResourceCapabilityAnalysisError("resource artifact device must be a string")
    try:
        return ResourceCapabilityConfig(
            pairs_per_split=_integer(payload["pairs_per_split"], "pairs_per_split"),
            batch_size=_integer(payload["batch_size"], "batch_size"),
            optimizer_updates=_integer(payload["optimizer_updates"], "optimizer_updates"),
            learning_rate=_number(payload["learning_rate"], "learning_rate"),
            weight_decay=_number(payload["weight_decay"], "weight_decay"),
            maximum_gradient_norm=_number(
                payload["maximum_gradient_norm"], "maximum_gradient_norm"
            ),
            static_widths=tuple(_integer(item, "static width") for item in widths),
            static_depths=tuple(_integer(item, "static depth") for item in depths),
            device=device,
        )
    except (TypeError, ValueError) as error:
        raise ResourceCapabilityAnalysisError("resource artifact config is invalid") from error


def _batch_sha256(batch: Mapping[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(batch):
        tensor = batch[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _dataset_batch(dataset: CapabilityDataset, indices: Sequence[int]) -> dict[str, Tensor]:
    rows = [dataset[index] for index in indices]
    return {
        name: torch.stack([row[name] for row in rows]) for name in ("tokens", "valid", "target")
    }


def _expected_dataset_payload(seed: int, config: ResourceCapabilityConfig) -> dict[str, object]:
    train = CapabilityDataset(
        DiscoverySplit.TRAIN,
        generation_seed=seed,
        pairs_per_capability=config.pairs_per_split,
        capabilities=(Capability.DISTANT_BINDING,),
    )
    probe = CapabilityDataset(
        DiscoverySplit.INNER_PROBE,
        generation_seed=seed,
        pairs_per_capability=config.pairs_per_split,
        capabilities=(Capability.DISTANT_BINDING,),
    )
    generator = torch.Generator().manual_seed(seed + 101)
    order = torch.empty(0, dtype=torch.long)
    cursor = 0
    stream = hashlib.sha256()
    for _ in range(config.optimizer_updates):
        if cursor + config.batch_size > len(order):
            order = torch.randperm(len(train), generator=generator)
            cursor = 0
        selected = order[cursor : cursor + config.batch_size].tolist()
        cursor += config.batch_size
        stream.update(_batch_sha256(_dataset_batch(train, selected)).encode())
    probe_indices = tuple(range(min(config.batch_size, len(probe))))
    return {
        "train": train.manifest(),
        "probe": probe.manifest(),
        "training_stream_sha256": stream.hexdigest(),
        "probe_batch_sha256": _batch_sha256(_dataset_batch(probe, probe_indices)),
        "same_stream_for_every_condition": True,
    }


def _expected_receipt(config: ResourceCapabilityConfig) -> dict[str, object]:
    plan = config.work_plan.to_dict()
    return {
        "plan": plan,
        "plan_sha256": _sha256(plan),
        "observed": {
            "optimizer_updates": config.optimizer_updates,
            "training_batches": config.optimizer_updates,
            "probe_evaluations": 2,
            "search_work_units": 0,
            "search_forward_macs": 0,
            "search_backward_macs": 0,
        },
        "is_exact": True,
    }


def _condition_outcomes(condition: Mapping[str, object], name: str) -> dict[str, float]:
    outcomes = {
        metric: _nested_number(condition, path, f"{name}.{metric}")
        for metric, path in _OUTCOME_PATHS.items()
    }
    if not math.isclose(
        outcomes["accuracy_delta"],
        outcomes["final_accuracy"] - outcomes["initial_accuracy"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ResourceCapabilityAnalysisError(f"condition {name} accuracy delta is inconsistent")
    outcomes["two_probe_accuracy_auc"] = (
        outcomes["initial_accuracy"] + outcomes["final_accuracy"]
    ) / 2.0
    outcomes["two_probe_loss_auc"] = (outcomes["initial_loss"] + outcomes["final_loss"]) / 2.0
    return outcomes


def load_resource_capability_artifact(path: Path) -> dict[str, object]:
    """Load one immutable run and validate every analysis-critical invariant."""

    resolved = path.resolve()
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ResourceCapabilityAnalysisError(
            f"cannot read resource artifact: {resolved}"
        ) from error
    artifact = _mapping(raw, "resource artifact")
    stored_hash = artifact.get("artifact_payload_sha256")
    if not isinstance(stored_hash, str):
        raise ResourceCapabilityAnalysisError("resource artifact has no payload hash")
    without_hash = dict(artifact)
    del without_hash["artifact_payload_sha256"]
    if _sha256(without_hash) != stored_hash:
        raise ResourceCapabilityAnalysisError("resource artifact payload hash mismatch")
    fixed = {
        "schema_version": RESOURCE_CAPABILITY_SCHEMA,
        "status": "PASS",
        "results_observed": True,
        "confirmatory_claims_allowed": False,
        "causal_claims_allowed": False,
        "superiority_claims_allowed": False,
        "external_data": False,
        "matching_fixed_before_outcomes": True,
        "selection_uses_task_performance": False,
    }
    for key, expected in fixed.items():
        if artifact.get(key) != expected:
            raise ResourceCapabilityAnalysisError(f"invalid resource artifact declaration: {key}")
    seed = artifact.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ResourceCapabilityAnalysisError("resource artifact seed is invalid")
    config = _config_from_payload(artifact.get("config"))
    preflight = _mapping(artifact.get("preflight"), "preflight")
    preflight_hash = preflight.get("preflight_sha256")
    if not isinstance(preflight_hash, str):
        raise ResourceCapabilityAnalysisError("preflight has no hash")
    unhashed_preflight = dict(preflight)
    del unhashed_preflight["preflight_sha256"]
    if _sha256(unhashed_preflight) != preflight_hash or preflight.get("status") != "FEASIBLE":
        raise ResourceCapabilityAnalysisError("preflight hash/status is invalid")
    if preflight != preflight_resource_capability(config):
        raise ResourceCapabilityAnalysisError("preflight differs from the locked analytic match")
    dataset = _mapping(artifact.get("dataset"), "dataset")
    for field in ("training_stream_sha256", "probe_batch_sha256"):
        _sha256_string(dataset.get(field), f"dataset {field}")
    if dataset != _expected_dataset_payload(seed, config):
        raise ResourceCapabilityAnalysisError("dataset manifests or stream hashes are not exact")
    shared_head = _mapping(artifact.get("shared_head"), "shared head")
    if shared_head.get("identical_initial_state_every_condition") is not True:
        raise ResourceCapabilityAnalysisError("conditions did not share one head initialization")
    head_hash = shared_head.get("initial_sha256")
    _sha256_string(head_hash, "shared head")
    conditions = _mapping(artifact.get("conditions"), "conditions")
    expected_conditions = {kind.value for kind in ResourceControlKind}
    if set(conditions) != expected_conditions:
        raise ResourceCapabilityAnalysisError("resource artifact condition grid is incomplete")
    target_profile = copy.deepcopy(_mapping(preflight["target_profile"], "target profile"))
    sham_profile = copy.deepcopy(target_profile)
    sham_profile["label"] = "no_primitives_resource_sham"
    sham_profile["control_kind"] = ResourceControlKind.NO_PRIMITIVES_RESOURCE_SHAM.value
    matches = _mapping(preflight["matches"], "preflight matches")
    parameter_match = _mapping(matches["parameter_matched"], "parameter match")
    train_mac_match = _mapping(matches["train_mac_matched"], "train MAC match")
    expected_profiles = {
        ResourceControlKind.TARGET.value: target_profile,
        ResourceControlKind.NO_PRIMITIVES_RESOURCE_SHAM.value: sham_profile,
        ResourceControlKind.STATIC_PARAMETER_MATCHED.value: _mapping(
            parameter_match["candidate_profile"], "parameter candidate profile"
        ),
        ResourceControlKind.STATIC_TRAIN_MAC_MATCHED.value: _mapping(
            train_mac_match["candidate_profile"], "train MAC candidate profile"
        ),
    }
    expected_receipt = _expected_receipt(config)
    for name, raw_condition in conditions.items():
        condition = _mapping(raw_condition, f"condition {name}")
        receipt = _mapping(condition.get("work_receipt"), f"condition {name} receipt")
        if receipt != expected_receipt or condition.get("finite_gradients") is not True:
            raise ResourceCapabilityAnalysisError(f"condition {name} has invalid work/gradients")
        if condition.get("work_receipt_sha256") != _sha256(receipt):
            raise ResourceCapabilityAnalysisError(f"condition {name} work receipt hash mismatch")
        if condition.get("head_initial_sha256") != head_hash:
            raise ResourceCapabilityAnalysisError(f"condition {name} used another head")
        profile = _mapping(condition.get("resource_profile"), f"condition {name} profile")
        if condition.get("resource_profile_sha256") != _sha256(profile):
            raise ResourceCapabilityAnalysisError(
                f"condition {name} resource profile hash mismatch"
            )
        if profile != expected_profiles[name]:
            raise ResourceCapabilityAnalysisError(f"condition {name} profile differs from match")
        _condition_outcomes(condition, name)
        for metric in _RESOURCE_FIELDS:
            value = _number(profile.get(metric), f"{name}.{metric}")
            if value < 0.0:
                raise ResourceCapabilityAnalysisError(f"{name}.{metric} must be non-negative")
    return artifact


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _summary(values: Mapping[int, float]) -> dict[str, JsonValue]:
    ordered = [values[seed] for seed in sorted(values)]
    return {
        "by_seed": {str(seed): values[seed] for seed in sorted(values)},
        "n": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "sample_standard_deviation": statistics.stdev(ordered) if len(ordered) >= 2 else None,
        "minimum": min(ordered),
        "maximum": max(ordered),
        "nulls_imputed": False,
    }


def _paired_summary(
    deltas: Mapping[int, float], *, bootstrap_replicates: int, seed: int
) -> dict[str, JsonValue]:
    values = np.asarray([deltas[item] for item in sorted(deltas)], dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(bootstrap_replicates, len(values)))
    estimates = np.sort(values[indices].mean(axis=1)).tolist()
    return {
        **_summary(deltas),
        "positive_fraction": float(np.mean(values > 0.0)),
        "bootstrap_mean_ci95": {
            "lower": _percentile(estimates, 0.025),
            "upper": _percentile(estimates, 0.975),
        },
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "evidence_status": (
            "DESCRIPTIVE_N_AT_LEAST_6" if len(values) >= MINIMUM_SEEDS else "UNDERPOWERED"
        ),
    }


def analyze_resource_capability_artifacts(
    paths: Sequence[Path],
    *,
    expected_seeds: Sequence[int],
    expected_config: ResourceCapabilityConfig,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 59_701_001,
) -> dict[str, JsonValue]:
    """Analyze an exact seed-paired grid without imputing or selecting by score."""

    seeds = tuple(expected_seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ResourceCapabilityAnalysisError("expected seeds must be non-empty and unique")
    if bootstrap_replicates < 100:
        raise ResourceCapabilityAnalysisError("bootstrap requires at least 100 replicates")
    runs: dict[int, tuple[Path, dict[str, object]]] = {}
    for path in paths:
        artifact = load_resource_capability_artifact(path)
        seed = cast(int, artifact["seed"])
        if seed in runs:
            raise ResourceCapabilityAnalysisError(f"duplicate resource seed: {seed}")
        if artifact.get("config") != expected_config.to_dict():
            raise ResourceCapabilityAnalysisError("resource artifact config differs from lock")
        runs[seed] = (path.resolve(), artifact)
    if set(runs) != set(seeds):
        raise ResourceCapabilityAnalysisError(
            f"resource seed grid mismatch; missing={sorted(set(seeds) - set(runs))}, "
            f"extra={sorted(set(runs) - set(seeds))}"
        )
    conditions = tuple(kind.value for kind in ResourceControlKind)
    values: dict[str, dict[str, dict[int, float]]] = {
        condition: {metric: {} for metric in (*_ALL_OUTCOMES, *_RESOURCE_FIELDS)}
        for condition in conditions
    }
    run_records: list[JsonValue] = []
    preflight_hashes: set[str] = set()
    for seed in seeds:
        path, artifact = runs[seed]
        preflight = _mapping(artifact["preflight"], "preflight")
        preflight_hashes.add(cast(str, preflight["preflight_sha256"]))
        condition_payload = _mapping(artifact["conditions"], "conditions")
        for name in conditions:
            condition_row = _mapping(condition_payload[name], name)
            profile = _mapping(condition_row["resource_profile"], f"{name}.profile")
            for metric, outcome in _condition_outcomes(condition_row, name).items():
                values[name][metric][seed] = outcome
            for metric in _RESOURCE_FIELDS:
                values[name][metric][seed] = _number(profile[metric], metric)
        run_records.append(
            {
                "seed": seed,
                "path": str(path),
                "file_sha256": _file_sha256(path),
                "artifact_payload_sha256": cast(JsonValue, artifact["artifact_payload_sha256"]),
            }
        )
    if len(preflight_hashes) != 1:
        raise ResourceCapabilityAnalysisError("runs do not share one pre-outcome match")

    summaries: dict[str, JsonValue] = {}
    for condition_name in conditions:
        summaries[condition_name] = {
            metric: _summary(values[condition_name][metric])
            for metric in (*_ALL_OUTCOMES, *_RESOURCE_FIELDS)
        }
    target = ResourceControlKind.TARGET.value
    contrasts: dict[str, JsonValue] = {}
    primary_gate_components: list[bool] = []
    for control_index, control in enumerate(conditions[1:]):
        metric_rows: dict[str, JsonValue] = {}
        for metric_index, metric in enumerate((*_ALL_OUTCOMES, *_RESOURCE_FIELDS)):
            deltas = {
                seed: values[target][metric][seed] - values[control][metric][seed] for seed in seeds
            }
            seed_material = bootstrap_seed + 1009 * control_index + 97 * metric_index
            metric_rows[metric] = _paired_summary(
                deltas,
                bootstrap_replicates=bootstrap_replicates,
                seed=seed_material,
            )
        final_accuracy = cast(dict[str, JsonValue], metric_rows["final_accuracy"])
        interval = cast(dict[str, JsonValue], final_accuracy["bootstrap_mean_ci95"])
        primary_gate_components.append(cast(float, interval["lower"]) > 0.0)
        contrasts[f"TARGET_MINUS_{control}"] = metric_rows
    gate_supported = len(seeds) >= MINIMUM_SEEDS
    gate_passed = gate_supported and all(primary_gate_components)
    payload: dict[str, JsonValue] = {
        "schema_version": RESOURCE_CAPABILITY_ANALYSIS_SCHEMA,
        "status": "PASS",
        "evidence_class": "RETROSPECTIVE_MECHANISTIC_DISCOVERY",
        "results_observed": True,
        "confirmatory_claims_allowed": False,
        "causal_superiority_claims_allowed": False,
        "general_superiority_claims_allowed": False,
        "equal_resource_claim_scope": "ONLY_THE_EXPLICIT_MATCHED_PAIR_FOR_EACH_CONTROL",
        "expected_seeds": list(seeds),
        "observed_artifacts": len(runs),
        "expected_artifacts": len(seeds),
        "observed_condition_cells": len(runs) * len(conditions),
        "expected_condition_cells": len(seeds) * len(conditions),
        "observed_runs": len(runs),
        "expected_runs": len(seeds),
        "config": cast(JsonValue, expected_config.to_dict()),
        "config_sha256": _sha256(expected_config.to_dict()),
        "preflight_sha256": next(iter(preflight_hashes)),
        "runs": run_records,
        "condition_summaries": summaries,
        "paired_contrasts": contrasts,
        "decision_gate": {
            "status": "PASSED" if gate_passed else ("FAILED" if gate_supported else "UNDERPOWERED"),
            "criterion": "TARGET_FINAL_ACCURACY_CI95_LOWER_ABOVE_EACH_CONTROL",
            "components": cast(JsonValue, primary_gate_components),
            "scope_if_passed": "DISTANT_BINDING_MATCHED_DISCOVERY_ONLY",
        },
        "bootstrap": {
            "method": "PAIRED_SEED_PERCENTILE_OF_MEAN",
            "replicates": bootstrap_replicates,
            "base_seed": bootstrap_seed,
        },
        "auc_definition": {
            "two_probe_accuracy_auc": "NORMALIZED_TRAPEZOID_OVER_INITIAL_AND_FINAL_PROBES",
            "two_probe_loss_auc": "NORMALIZED_TRAPEZOID_OVER_INITIAL_AND_FINAL_PROBES",
            "full_learning_curve_auc_available": False,
        },
        "nulls_imputed": False,
    }
    payload["analysis_payload_sha256"] = _sha256(payload)
    return payload


def analyze_locked_resource_capability_directory(
    artifacts_root: Path,
    config_path: Path,
    *,
    bootstrap_replicates: int = LOCKED_BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = LOCKED_BOOTSTRAP_SEED,
) -> dict[str, JsonValue]:
    if (
        bootstrap_replicates != LOCKED_BOOTSTRAP_REPLICATES
        or bootstrap_seed != LOCKED_BOOTSTRAP_SEED
    ):
        raise ResourceCapabilityAnalysisError("locked resource bootstrap settings changed")
    config, seeds = load_resource_capability_config(config_path)
    paths = tuple(sorted(artifacts_root.resolve().glob("seed_*.json")))
    return analyze_resource_capability_artifacts(
        paths,
        expected_seeds=seeds,
        expected_config=config,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
    )


def write_resource_capability_analysis(path: Path, payload: Mapping[str, JsonValue]) -> str:
    stored = payload.get("analysis_payload_sha256")
    if not isinstance(stored, str):
        raise ResourceCapabilityAnalysisError("analysis payload has no hash")
    without_hash = dict(payload)
    del without_hash["analysis_payload_sha256"]
    if _sha256(without_hash) != stored:
        raise ResourceCapabilityAnalysisError("analysis payload hash mismatch")
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError as error:
            raise FileExistsError(
                f"refusing to overwrite resource analysis: {destination}"
            ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return _file_sha256(destination)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--artifacts-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=LOCKED_BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=LOCKED_BOOTSTRAP_SEED)
    arguments = parser.parse_args(argv)
    payload = analyze_locked_resource_capability_directory(
        arguments.artifacts_root,
        arguments.config,
        bootstrap_replicates=arguments.bootstrap_replicates,
        bootstrap_seed=arguments.bootstrap_seed,
    )
    write_resource_capability_analysis(arguments.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
