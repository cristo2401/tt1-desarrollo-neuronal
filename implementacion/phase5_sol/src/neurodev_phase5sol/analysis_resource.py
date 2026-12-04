"""Analisis retrospectivo de SOL V12 frente a controles estaticos de recursos."""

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

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from neurodev_phase5sol.arena import ArenaSplit, PrimitiveArena
from neurodev_phase5sol.io import (
    canonical_json_sha256,
    sha256_file,
    verify_hashed_torch_bundle,
    write_json_atomic,
)

SOL_SCHEMA: Final = "phase5-sol-arena-pilot-v1"
STATIC_SCHEMA: Final = "phase5-sol-static-arena-pilot-v1"
OUTPUT_SCHEMA: Final = "phase5-sol-v12-resource-controls-analysis-v1"
SOL_CONDITION: Final = "SOL_FULL_T2"
STATIC_CONDITIONS: Final = ("STATIC_PARAM_MATCHED", "STATIC_COMPUTE_MATCHED")
EXPECTED_SEEDS: Final = (50_901, 50_902, 50_903, 50_904, 50_905, 50_906)
CHECKPOINT_STEPS: Final = (0.0, 60.0, 120.0, 240.0)
SPLITS: Final = tuple(split.value for split in ArenaSplit)

RESOURCE_PROFILES: Final[dict[str, dict[str, int]]] = {
    SOL_CONDITION: {
        "allocated_parameters": 73_789,
        "trainable_parameters": 73_789,
        "forward_macs_per_step": 59_822_208,
        "differentiable_forward_macs_per_step": 59_822_208,
        "training_macs_per_step": 179_466_624,
    },
    "STATIC_PARAM_MATCHED": {
        "allocated_parameters": 73_682,
        "trainable_parameters": 73_682,
        "forward_macs_per_step": 4_684_800,
        "differentiable_forward_macs_per_step": 4_684_800,
        "training_macs_per_step": 14_054_400,
    },
    "STATIC_COMPUTE_MATCHED": {
        "allocated_parameters": 916_482,
        "trainable_parameters": 916_482,
        "forward_macs_per_step": 58_523_648,
        "differentiable_forward_macs_per_step": 58_523_648,
        "training_macs_per_step": 175_570_944,
    },
}


@dataclass(frozen=True, slots=True)
class _Run:
    root: Path
    json_path: Path
    payload: dict[str, Any]
    checkpoint_manifest: dict[str, Any]

    @property
    def seed(self) -> int:
        return _integer(self.payload.get("seed"), "seed")

    @property
    def condition(self) -> str:
        value = self.payload.get("condition")
        if not isinstance(value, str):
            raise TypeError(f"condition must be a string in {self.json_path}")
        return value


class _IndexDataset(Dataset[int]):
    """Proxy sin datos: reproduce unicamente los indices usados por DataLoader."""

    def __init__(self, length: int) -> None:
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> int:
        return index


def analyze_resource_controls(
    sol_root: Path,
    static_root: Path,
    *,
    output_path: Path | None = None,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 5_912_031,
) -> dict[str, Any]:
    """Valida 6 seeds pareados y produce solo estadistica descriptiva post-hoc."""

    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int):
        raise TypeError("bootstrap_seed must be an integer")
    arena_contract = _canonical_arena_contract()
    sol_runs = _load_runs(
        sol_root,
        schema=SOL_SCHEMA,
        allowed_conditions=(SOL_CONDITION,),
        arena_contract=arena_contract,
    )
    static_runs = _load_runs(
        static_root,
        schema=STATIC_SCHEMA,
        allowed_conditions=STATIC_CONDITIONS,
        arena_contract=arena_contract,
    )
    _validate_design(sol_runs, static_runs)
    by_condition = {
        SOL_CONDITION: sorted(sol_runs, key=lambda run: run.seed),
        **{
            condition: sorted(
                (run for run in static_runs if run.condition == condition),
                key=lambda run: run.seed,
            )
            for condition in STATIC_CONDITIONS
        },
    }
    conditions = {
        condition: _condition_summary(runs)
        for condition, runs in by_condition.items()
    }
    comparisons: dict[str, Any] = {}
    for static_condition in STATIC_CONDITIONS:
        label = f"SOL_FULL_T2_minus_{static_condition}"
        comparisons[label] = {
            "direction": f"SOL_FULL_T2 - {static_condition}",
            "interpretation": "RETROSPECTIVE_DESCRIPTIVE_PAIRED_DELTA",
            "endpoint": {
                split: _paired_delta(
                    by_condition[SOL_CONDITION],
                    by_condition[static_condition],
                    split=split,
                    metric="endpoint",
                    label=f"{label}/endpoint/{split}",
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
                for split in SPLITS
            },
            "auc": {
                split: _paired_delta(
                    by_condition[SOL_CONDITION],
                    by_condition[static_condition],
                    split=split,
                    metric="auc",
                    label=f"{label}/auc/{split}",
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
                for split in SPLITS
            },
        }
    resources = _resource_summary()
    manifest = _input_manifest([*sol_runs, *static_runs])
    payload: dict[str, Any] = {
        "schema": OUTPUT_SCHEMA,
        "status": "RETROSPECTIVE_CONTAMINATED_DESCRIPTIVE_ONLY",
        "posthoc_amendment": True,
        "retrospective_contaminated": True,
        "descriptive_only": True,
        "scientific_claims_allowed": False,
        "causal_claims_allowed": False,
        "confirmatory": False,
        "confirmatory_claims_allowed": False,
        "significance_testing_performed": False,
        "confirmatory_rescue_attempted": False,
        "interpretation_warning": (
            "Post-hoc resource amendment after SOL V12 results were observed. "
            "All intervals are descriptive bootstrap summaries; no significance, "
            "causal effect, or confirmatory rescue is claimed."
        ),
        "analysis_config": {
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_target": "paired_delta_mean",
            "bootstrap_interval": "deterministic_percentile_95",
            "sd_definition": "sample_sd",
            "positive_fraction_definition": "strictly_greater_than_zero",
        },
        "paired_protocol": {
            "seeds": list(EXPECTED_SEEDS),
            "seed_count": 6,
            "steps": 240,
            "batch_size": 64,
            "checkpoints": list(CHECKPOINT_STEPS),
            "all_conditions_exactly_paired": True,
            "training_order_certificate": _training_order_certificate(
                int(
                    cast(dict[str, Any], arena_contract["dataset_manifests"])[
                        ArenaSplit.TRAIN_DISCOVERY.value
                    ]["samples"]
                )
            ),
        },
        "arena_contract": arena_contract,
        "resources": resources,
        "conditions": conditions,
        "paired_comparisons": comparisons,
        "integrity": {
            "all_json_frozen_evaluation_hashes_valid": True,
            "all_checkpoint_state_hashes_match_json": True,
            "all_checkpoint_sidecars_valid": True,
            "all_arena_audits_match_canonical": True,
            "all_dataset_manifests_match_canonical": True,
            "input_files": manifest,
        },
    }
    payload["analysis_input_hash"] = canonical_json_sha256(
        {
            "analysis_config": payload["analysis_config"],
            "arena_contract": arena_contract,
            "input_files": manifest,
            "resources": resources,
        }
    )
    primitive = _json_roundtrip(payload)
    if output_path is not None:
        write_json_atomic(output_path, primitive)
    return primitive


def _load_runs(
    root: Path,
    *,
    schema: str,
    allowed_conditions: Sequence[str],
    arena_contract: Mapping[str, Any],
) -> list[_Run]:
    resolved = root.resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(root)
    runs: list[_Run] = []
    seen: set[tuple[int, str]] = set()
    for path in sorted(resolved.rglob("*.json")):
        if path.name.endswith(".sha256.json"):
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema") != schema:
            continue
        payload = {str(key): value for key, value in raw.items()}
        condition = payload.get("condition")
        if condition not in allowed_conditions:
            continue
        seed = _integer(payload.get("seed"), "seed")
        if not isinstance(condition, str):
            raise TypeError(f"condition must be a string in {path}")
        key = (seed, condition)
        if key in seen:
            raise ValueError(f"duplicate seed/condition {key} below {root}")
        seen.add(key)
        _validate_json_run(payload, path, schema, arena_contract)
        checkpoint_manifest = _validate_checkpoint(payload, path, schema)
        runs.append(_Run(resolved, path.resolve(), payload, checkpoint_manifest))
    if not runs:
        raise ValueError(f"no eligible {schema} runs found under {root}")
    return runs


def _validate_json_run(
    payload: Mapping[str, Any],
    path: Path,
    schema: str,
    arena_contract: Mapping[str, Any],
) -> None:
    condition = payload.get("condition")
    if schema == SOL_SCHEMA:
        if condition != SOL_CONDITION or payload.get("status") != "TECHNICAL_DISCOVERY_ONLY":
            raise ValueError(f"non-canonical SOL run in {path}")
    else:
        if payload.get("status") != "RETROSPECTIVE_CONTAMINATED_DISCOVERY":
            raise ValueError(f"static run lacks retrospective status in {path}")
        if payload.get("causal_claims_allowed") is not False:
            raise ValueError(f"static causal flag is invalid in {path}")
        if payload.get("confirmatory_claims_allowed") is not False:
            raise ValueError(f"static confirmatory flag is invalid in {path}")
        canonical = _mapping(payload.get("canonical_protocol"), "canonical_protocol", path)
        expected_protocol: dict[str, Any] = {
            "steps": 240,
            "batch_size": 64,
            "checkpoints": [0, 60, 120, 240],
            "optimizer": "AdamW",
            "learning_rate": 7.0e-4,
            "weight_decay": 8.0e-5,
            "gradient_clip": 3.0,
            "this_run_matches_canonical_protocol": True,
        }
        if canonical != expected_protocol:
            raise ValueError(f"static canonical protocol mismatch in {path}")
        _validate_static_resources(payload, path)
    if payload.get("scientific_claims_allowed") is not False:
        raise ValueError(f"scientific claims flag is invalid in {path}")
    config = _mapping(payload.get("config"), "config", path)
    if config.get("steps") != 240 or config.get("batch_size") != 64:
        raise ValueError(f"run is not 240-step/B64 in {path}")
    audit = _mapping(payload.get("arena_audit"), "arena_audit", path)
    if canonical_json_sha256(audit) != arena_contract["arena_audit_sha256"]:
        raise ValueError(f"arena audit differs from canonical manifest in {path}")
    integrity = _mapping(payload.get("integrity"), "integrity", path)
    before = _sha256(
        integrity.get("model_hash_before_frozen_eval"),
        "model_hash_before_frozen_eval",
        path,
    )
    after = _sha256(
        integrity.get("model_hash_after_frozen_eval"),
        "model_hash_after_frozen_eval",
        path,
    )
    if integrity.get("frozen_eval_unchanged") is not True or before != after:
        raise ValueError(f"frozen evaluation hash mismatch in {path}")
    for field in (
        "legacy_data_loaded",
        "legacy_validation_or_test_loaded",
        "new_external_data_loaded",
        "confirmatory_arena_created",
    ):
        if integrity.get(field) is not False:
            raise ValueError(f"integrity field {field} is invalid in {path}")
    if integrity.get("memory_writes") != 0:
        raise ValueError(f"memory writes are nonzero in {path}")
    curves = _mapping(payload.get("curves"), "curves", path)
    auc = _mapping(payload.get("auc"), "auc", path)
    if set(curves) != set(SPLITS) or set(auc) != set(SPLITS):
        raise ValueError(f"split set differs from canonical Arena in {path}")
    for split in SPLITS:
        raw_rows = curves[split]
        if not isinstance(raw_rows, list):
            raise TypeError(f"curve {split} must be an array in {path}")
        rows = [_mapping(row, f"curves.{split}", path) for row in raw_rows]
        steps = tuple(_finite(row.get("step"), "step", path) for row in rows)
        if steps != CHECKPOINT_STEPS:
            raise ValueError(f"checkpoint schedule differs for {split} in {path}")
        scores = [_finite(row.get("score"), "score", path) for row in rows]
        if any(not 0.0 <= score <= 1.0 for score in scores):
            raise ValueError(f"score outside [0,1] in {path}")
        reported_auc = _finite(auc.get(split), f"auc.{split}", path)
        computed_auc = _trapezoid_auc(steps, scores)
        if not math.isclose(reported_auc, computed_auc, abs_tol=1.0e-12):
            raise ValueError(f"AUC does not match canonical curve in {path}")


def _validate_static_resources(payload: Mapping[str, Any], path: Path) -> None:
    condition = payload.get("condition")
    if condition not in STATIC_CONDITIONS or not isinstance(condition, str):
        raise ValueError(f"unknown static condition in {path}")
    expected = RESOURCE_PROFILES[condition]
    parameters = _mapping(payload.get("parameters"), "parameters", path)
    if parameters.get("total") != expected["allocated_parameters"]:
        raise ValueError(f"static parameter count mismatch in {path}")
    if parameters.get("trainable") != expected["trainable_parameters"]:
        raise ValueError(f"static trainable parameter count mismatch in {path}")
    profile = _mapping(
        payload.get("symbolic_resource_profile"), "symbolic_resource_profile", path
    )
    for field, expected_value in expected.items():
        if profile.get(field) != expected_value:
            raise ValueError(f"static resource {field} mismatch in {path}")
    if profile.get("batch_size") != 64 or profile.get("selection_uses_performance") is not False:
        raise ValueError(f"static resource protocol mismatch in {path}")
    reference = _mapping(profile.get("sol_reference"), "sol_reference", path)
    expected_sol = RESOURCE_PROFILES[SOL_CONDITION]
    for field in (
        "allocated_parameters",
        "forward_macs_per_step",
        "training_macs_per_step",
    ):
        if reference.get(field) != expected_sol[field]:
            raise ValueError(f"static SOL resource reference mismatch in {path}")
    selection = _mapping(payload.get("selection"), "selection", path)
    expected_architecture = {
        "STATIC_PARAM_MATCHED": (4, 120),
        "STATIC_COMPUTE_MATCHED": (4, 512),
    }[condition]
    if (selection.get("depth"), selection.get("width")) != expected_architecture:
        raise ValueError(f"static fixed architecture mismatch in {path}")
    if selection.get("targets_or_scores_inspected_for_selection") is not False:
        raise ValueError(f"static selection was not performance-blind in {path}")


def _validate_checkpoint(
    payload: Mapping[str, Any], json_path: Path, result_schema: str
) -> dict[str, Any]:
    checkpoint = json_path.with_suffix(".pt")
    sidecar = checkpoint.with_suffix(".pt.sha256.json")
    verified = verify_hashed_torch_bundle(checkpoint)
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError(f"checkpoint must contain an object: {checkpoint}")
    checkpoint_payload = {str(key): value for key, value in raw.items()}
    expected_schema = (
        "phase5-sol-arena-pilot-checkpoint-v1"
        if result_schema == SOL_SCHEMA
        else "phase5-sol-static-arena-pilot-checkpoint-v1"
    )
    if checkpoint_payload.get("schema") != expected_schema:
        raise ValueError(f"checkpoint schema mismatch: {checkpoint}")
    for field in ("seed", "condition"):
        if checkpoint_payload.get(field) != payload.get(field):
            raise ValueError(f"checkpoint {field} mismatch: {checkpoint}")
    audit = _mapping(payload.get("arena_audit"), "arena_audit", json_path)
    if checkpoint_payload.get("arena_spec_hash") != audit.get("arena_spec_hash"):
        raise ValueError(f"checkpoint Arena hash mismatch: {checkpoint}")
    state = checkpoint_payload.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise TypeError(f"checkpoint state_dict is invalid: {checkpoint}")
    state_hash = _state_dict_sha256(state, checkpoint)
    integrity = _mapping(payload.get("integrity"), "integrity", json_path)
    if state_hash != integrity.get("model_hash_after_frozen_eval"):
        raise ValueError(f"checkpoint state differs from frozen JSON hash: {checkpoint}")
    if result_schema == STATIC_SCHEMA and checkpoint_payload.get("model_state_sha256") != state_hash:
        raise ValueError(f"static checkpoint embedded state hash mismatch: {checkpoint}")
    return {
        "json_sha256": sha256_file(json_path),
        "checkpoint_sha256": str(verified["sha256"]),
        "checkpoint_bytes": int(cast(int, verified["bytes"])),
        "sidecar_sha256": sha256_file(sidecar),
        "checkpoint_schema": expected_schema,
        "checkpoint_model_state_sha256": state_hash,
    }


def _state_dict_sha256(state: Mapping[object, object], source: Path) -> str:
    tensors: list[tuple[str, Tensor]] = []
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, Tensor):
            raise TypeError(f"checkpoint state contains a non-tensor entry: {source}")
        tensors.append((name, value))
    digest = hashlib.sha256()
    for name, value in sorted(tensors):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(
            json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii")
        )
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _validate_design(sol_runs: Sequence[_Run], static_runs: Sequence[_Run]) -> None:
    sol_seeds = tuple(sorted(run.seed for run in sol_runs))
    if sol_seeds != EXPECTED_SEEDS or len(sol_runs) != 6:
        raise ValueError(f"SOL must contain exactly the six canonical seeds: {sol_seeds}")
    for condition in STATIC_CONDITIONS:
        selected = [run for run in static_runs if run.condition == condition]
        seeds = tuple(sorted(run.seed for run in selected))
        if seeds != EXPECTED_SEEDS or len(selected) != 6:
            raise ValueError(
                f"{condition} must contain exactly the six canonical seeds: {seeds}"
            )
    if len(static_runs) != 12:
        raise ValueError("static root must contain exactly 12 eligible runs")


def _canonical_arena_contract() -> dict[str, Any]:
    arena = PrimitiveArena()
    audit = _json_roundtrip(arena.audit().to_dict())
    datasets: dict[str, Any] = {}
    for split in ArenaSplit:
        dataset = arena.dataset(split)
        manifest = _json_roundtrip(dataset.manifest())
        datasets[split.value] = {
            "dataset_spec_hash": dataset.dataset_spec_hash,
            "manifest_sha256": canonical_json_sha256(manifest),
            "samples": len(dataset),
            "class_counts": manifest["class_counts"],
        }
    return {
        "arena_spec_hash": arena.arena_spec_hash,
        "arena_audit_sha256": canonical_json_sha256(audit),
        "dataset_manifests": datasets,
        "verification_basis": (
            "Each run stores the complete canonical Arena audit and its checkpoint repeats "
            "arena_spec_hash. dataset_spec_hash was not emitted by the original pilot JSON; "
            "it is deterministically reconstructed from the exact matched Arena specification."
        ),
        "dataset_hashes_logged_directly_in_original_run_json": False,
        "dataset_hashes_reconstructed_without_training": True,
    }


def _training_order_certificate(dataset_length: int) -> dict[str, Any]:
    sequences: dict[str, Any] = {}
    for seed in EXPECTED_SEEDS:
        generator = torch.Generator().manual_seed(seed + 101)
        loader = DataLoader(
            _IndexDataset(dataset_length),
            batch_size=64,
            shuffle=True,
            generator=generator,
            num_workers=0,
            drop_last=False,
        )
        iterator = iter(loader)
        indices: list[int] = []
        for _ in range(240):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            if not isinstance(batch, Tensor):
                raise TypeError("index proxy DataLoader must return a Tensor")
            indices.extend(int(value) for value in batch.tolist())
        encoded = json.dumps(indices, separators=(",", ":")).encode("ascii")
        sequences[str(seed)] = {
            "index_sequence_sha256": hashlib.sha256(encoded).hexdigest(),
            "updates": 240,
            "examples": len(indices),
            "complete_dataset_passes": len(indices) // dataset_length,
            "shared_by_conditions": [SOL_CONDITION, *STATIC_CONDITIONS],
        }
    return {
        "schema": "phase5-sol-v12-training-order-certificate-v1",
        "method": "DATALOADER_INDEX_PROXY_RECONSTRUCTION",
        "dataset_length": dataset_length,
        "batch_size": 64,
        "shuffle": True,
        "generator_seed_formula": "seed + 101",
        "num_workers": 0,
        "drop_last": False,
        "iterator_restart_policy": "restart_after_StopIteration_with_persistent_generator",
        "sequences": sequences,
        "certificate_sha256": canonical_json_sha256(sequences),
        "same_sequence_used_by_all_conditions_for_each_seed": True,
        "reconstructed_from_locked_runner_not_recorded_during_run": True,
        "limitation": (
            "The index order is reproducible from the locked runner contract but was not "
            "persisted as an in-run index trace."
        ),
    }


def _condition_summary(runs: Sequence[_Run]) -> dict[str, Any]:
    return {
        "runs": len(runs),
        "seeds": [run.seed for run in runs],
        "resources": RESOURCE_PROFILES[runs[0].condition],
        "endpoint": {
            split: _descriptive([_metric_value(run, split, "endpoint") for run in runs])
            for split in SPLITS
        },
        "auc": {
            split: _descriptive([_metric_value(run, split, "auc") for run in runs])
            for split in SPLITS
        },
    }


def _paired_delta(
    sol_runs: Sequence[_Run],
    static_runs: Sequence[_Run],
    *,
    split: str,
    metric: str,
    label: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    sol = {run.seed: run for run in sol_runs}
    static = {run.seed: run for run in static_runs}
    paired = [
        {
            "seed": seed,
            "sol": _metric_value(sol[seed], split, metric),
            "static": _metric_value(static[seed], split, metric),
            "delta": _metric_value(sol[seed], split, metric)
            - _metric_value(static[seed], split, metric),
        }
        for seed in EXPECTED_SEEDS
    ]
    deltas = [float(row["delta"]) for row in paired]
    derived_seed = _derived_seed(bootstrap_seed, label)
    lower, upper = _bootstrap_mean_interval(deltas, bootstrap_resamples, derived_seed)
    return {
        "n": 6,
        "paired_deltas": paired,
        **_descriptive(deltas),
        "bootstrap_mean_95_ci": {
            "lower": lower,
            "upper": upper,
            "resamples": bootstrap_resamples,
            "seed": derived_seed,
            "method": "deterministic_percentile_descriptive",
        },
        "significance_interpretation_allowed": False,
    }


def _metric_value(run: _Run, split: str, metric: str) -> float:
    if metric == "auc":
        auc = _mapping(run.payload["auc"], "auc", run.json_path)
        return _finite(auc[split], f"auc.{split}", run.json_path)
    curves = _mapping(run.payload["curves"], "curves", run.json_path)
    rows = curves[split]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"empty curve in {run.json_path}")
    endpoint = _mapping(rows[-1], f"curves.{split}[-1]", run.json_path)
    return _finite(endpoint["score"], f"endpoint.{split}", run.json_path)


def _descriptive(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("descriptive statistics require values")
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
        "positive_fraction": sum(value > 0.0 for value in values) / len(values),
    }


def _bootstrap_mean_interval(
    values: Sequence[float], resamples: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    size = len(values)
    means = sorted(
        statistics.fmean(values[rng.randrange(size)] for _ in range(size))
        for _ in range(resamples)
    )
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _percentile(values: Sequence[float], probability: float) -> float:
    position = probability * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _resource_summary() -> dict[str, Any]:
    sol = RESOURCE_PROFILES[SOL_CONDITION]
    ratios: dict[str, Any] = {}
    for condition in STATIC_CONDITIONS:
        static = RESOURCE_PROFILES[condition]
        ratios[condition] = {
            "allocated_parameter_ratio_static_over_sol": (
                static["allocated_parameters"] / sol["allocated_parameters"]
            ),
            "forward_mac_ratio_static_over_sol": (
                static["forward_macs_per_step"] / sol["forward_macs_per_step"]
            ),
            "training_mac_ratio_static_over_sol": (
                static["training_macs_per_step"] / sol["training_macs_per_step"]
            ),
            "allocated_parameter_difference_static_minus_sol": (
                static["allocated_parameters"] - sol["allocated_parameters"]
            ),
            "training_mac_difference_static_minus_sol": (
                static["training_macs_per_step"] - sol["training_macs_per_step"]
            ),
            "absolute_parameter_mismatch_fraction": abs(
                static["allocated_parameters"] - sol["allocated_parameters"]
            )
            / sol["allocated_parameters"],
            "absolute_training_mac_mismatch_fraction": abs(
                static["training_macs_per_step"] - sol["training_macs_per_step"]
            )
            / sol["training_macs_per_step"],
        }
    return {
        "method": "V12_R2_FROZEN_EXACT_RESOURCE_COUNTS",
        "batch_size": 64,
        "training_step_convention": "forward + 2 * differentiable_forward",
        "conditions": RESOURCE_PROFILES,
        "ratios_to_sol": ratios,
    }


def _input_manifest(runs: Sequence[_Run]) -> list[dict[str, Any]]:
    return [
        {
            "role": "sol" if run.condition == SOL_CONDITION else "static",
            "condition": run.condition,
            "seed": run.seed,
            "json_relative_path": str(run.json_path.relative_to(run.root)),
            **run.checkpoint_manifest,
        }
        for run in sorted(runs, key=lambda item: (item.condition, item.seed))
    ]


def _trapezoid_auc(steps: Sequence[float], scores: Sequence[float]) -> float:
    area = 0.0
    for index in range(1, len(steps)):
        width = (steps[index] - steps[index - 1]) / 240.0
        area += width * (scores[index - 1] + scores[index]) / 2.0
    return area


def _derived_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _mapping(value: Any, label: str, source: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object in {source}")
    return {str(key): item for key, item in value.items()}


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return int(value)


def _finite(value: Any, label: str, source: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric in {source}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite in {source}")
    return number


def _sha256(value: Any, label: str, source: Path) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"invalid {label} in {source}")
    return value


def _json_roundtrip(payload: Mapping[str, Any]) -> dict[str, Any]:
    decoded = json.loads(json.dumps(payload, sort_keys=True, allow_nan=False))
    if not isinstance(decoded, dict):
        raise TypeError("resource analysis JSON root must remain an object")
    return cast(dict[str, Any], decoded)


__all__ = ["analyze_resource_controls"]
