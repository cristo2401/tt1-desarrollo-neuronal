#!/usr/bin/env python3
"""Audit the registered Phase 2 pilot and emit aggregate machine-readable evidence."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import polars as pl
import torch
from neurodev.observability.hashing import canonical_sha256
from neurodev.observability.metric_store import read_metrics
from omegaconf import OmegaConf
from torch import Tensor, nn

from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock
from neurodev_phase2.models.small_cnn import SmallCNN
from neurodev_phase2.morphisms.optimizer_transfer import assert_optimizer_coverage


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser


def _json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _stats(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "sample_stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _load_resolved_config(path: Path) -> dict[str, Any]:
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True, enum_to_str=True)
    if not isinstance(payload, dict):
        raise TypeError(f"resolved config is not a mapping: {path}")
    return cast(dict[str, Any], payload)


def _seed_invariant_config_hash(config: dict[str, Any]) -> str:
    normalized = cast(dict[str, Any], json.loads(json.dumps(config)))
    runtime = cast(dict[str, Any], normalized["runtime"])
    for key in tuple(runtime):
        if key == "seed_profile" or key.startswith("seed_"):
            runtime.pop(key)
    return canonical_sha256(normalized)


def _build_checkpoint_model(state: dict[str, Tensor]) -> nn.Module:
    if "hidden.weight" in state:
        hidden = state["hidden.weight"]
        second = state.get("second_hidden.weight")
        output = state["output.weight"]
        model = DynamicMLP(
            input_features=int(hidden.shape[1]),
            hidden_width=int(hidden.shape[0]),
            classes=int(output.shape[0]),
            second_hidden_width=int(second.shape[0]) if second is not None else None,
        )
        block_indices = {
            int(name.split(".")[1]) for name in state if name.startswith("blocks.")
        }
        for _ in sorted(block_indices):
            model.blocks.append(ResidualMLPBlock(int(hidden.shape[0])))
        return model
    if "conv1.weight" in state:
        return SmallCNN(
            conv1_channels=int(state["conv1.weight"].shape[0]),
            conv2_channels=int(state["conv2.weight"].shape[0]),
            classes=int(state["classifier.weight"].shape[0]),
        )
    raise ValueError("unknown trained checkpoint anatomy")


def _verify_checkpoint_payload(
    checkpoint_path: Path,
    expected_architecture_hash: str,
    config_hash: str,
    global_step: int,
) -> dict[str, Any]:
    payload = cast(
        dict[str, Any], torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    )
    if int(payload["global_step"]) != global_step:
        raise RuntimeError(f"checkpoint step mismatch: {checkpoint_path}")
    if payload["metadata"]["config_hash"] != config_hash:
        raise RuntimeError(f"checkpoint config hash mismatch: {checkpoint_path}")
    if payload["architecture_hash"] != expected_architecture_hash:
        raise RuntimeError(f"unexpected checkpoint architecture: {checkpoint_path}")
    if canonical_sha256(payload["architecture"]) != payload["architecture_hash"]:
        raise RuntimeError(f"checkpoint architecture hash mismatch: {checkpoint_path}")

    state = cast(dict[str, Tensor], payload["model"])
    model = _build_checkpoint_model(state)
    model.load_state_dict(state, strict=True)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.load_state_dict(payload["optimizer"])
    assert_optimizer_coverage(optimizer, model)
    example = torch.zeros(2, 1, 28, 28)
    with torch.inference_mode():
        if not bool(torch.isfinite(model(example)).all()):
            raise RuntimeError(f"non-finite checkpoint reconstruction: {checkpoint_path}")
    return payload


def _verify_checkpoint(run: Path, manifest: dict[str, Any], summary: dict[str, Any]) -> bool:
    checkpoint_path = Path(str(summary["final_checkpoint"]))
    if not checkpoint_path.is_file():
        checkpoint_path = run / "checkpoints" / checkpoint_path.name
    snapshots = sorted((run / "architectures").glob("architecture_v*.json"))
    expected_snapshots = int(summary["final_architecture_version"]) + 1
    if len(snapshots) != expected_snapshots:
        raise RuntimeError(f"architecture history is incomplete: {run.name}")
    final_architecture_hash = str(_json(snapshots[-1])["architecture_hash"])
    payload = _verify_checkpoint_payload(
        checkpoint_path,
        final_architecture_hash,
        str(manifest["config_hash"]),
        int(summary["resources"]["global_step"]),
    )
    if final_architecture_hash != payload["architecture_hash"]:
        raise RuntimeError(f"final snapshot does not match checkpoint: {run.name}")
    return True


def _metric_identity(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select(
        "global_step", "epoch", "task_id", "split", "metric_name", "metric_value"
    )


def _model_tensors_equal(left: Path, right: Path) -> bool:
    left_payload = cast(
        dict[str, Any],
        torch.load(
            sorted((left / "checkpoints").glob("*final.pt"))[-1],
            map_location="cpu",
            weights_only=False,
        ),
    )
    right_payload = cast(
        dict[str, Any],
        torch.load(
            sorted((right / "checkpoints").glob("*final.pt"))[-1],
            map_location="cpu",
            weights_only=False,
        ),
    )
    left_state = cast(dict[str, Tensor], left_payload["model"])
    right_state = cast(dict[str, Tensor], right_payload["model"])
    return left_state.keys() == right_state.keys() and all(
        torch.equal(left_state[name], right_state[name]) for name in left_state
    )


def _phase1_compatibility(phase1_run: Path, phase2_run: Path) -> dict[str, Any]:
    p1_metrics = _metric_identity(read_metrics(phase1_run / "metrics"))
    p2_metrics = _metric_identity(read_metrics(phase2_run / "metrics"))
    p1_payload = cast(
        dict[str, Any],
        torch.load(
            sorted((phase1_run / "checkpoints").glob("step_*.pt"))[-1],
            map_location="cpu",
            weights_only=False,
        ),
    )
    p2_payload = cast(
        dict[str, Any],
        torch.load(
            sorted((phase2_run / "checkpoints").glob("*final.pt"))[-1],
            map_location="cpu",
            weights_only=False,
        ),
    )
    mapping = {
        "model.linear_1.weight": "hidden.weight",
        "model.linear_1.bias": "hidden.bias",
        "model.linear_2.weight": "second_hidden.weight",
        "model.linear_2.bias": "second_hidden.bias",
        "model.classifier.weight": "output.weight",
        "model.classifier.bias": "output.bias",
    }
    p1_state = cast(dict[str, Tensor], p1_payload["model_state"])
    p2_state = cast(dict[str, Tensor], p2_payload["model"])
    return {
        "metric_rows": p1_metrics.height,
        "metric_coordinates_and_values_exact": p1_metrics.equals(p2_metrics),
        "final_model_tensors_exact": all(
            torch.equal(p1_state[p1_name], p2_state[p2_name])
            for p1_name, p2_name in mapping.items()
        ),
        "global_step_exact": p1_payload["global_step"] == p2_payload["global_step"],
    }


def _record(run: Path, seed: str, condition: str) -> dict[str, Any]:
    manifest = _json(run / "manifest.json")
    summary = _json(run / "summary.json")
    if manifest["condition"] != condition or summary["condition"] != condition:
        raise RuntimeError(f"condition mismatch: {run.name}")
    if manifest["seed_profile"] != seed or summary["seed_profile"] != seed:
        raise RuntimeError(f"seed mismatch: {run.name}")
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    if events[-1]["event_type"] != "RUN_FINISHED":
        raise RuntimeError(f"run did not finish: {run.name}")
    if any(event["event_type"] == "RUN_FAILED" for event in events):
        raise RuntimeError(f"run contains RUN_FAILED: {run.name}")
    metrics = read_metrics(run / "metrics")
    splits = set(metrics["split"].unique().to_list())
    if not splits <= {"train", "validation"}:
        raise RuntimeError(f"unauthorized split in {run.name}: {splits}")
    if bool(summary["sealed_test_accessed"]):
        raise RuntimeError(f"sealed test was accessed: {run.name}")
    _verify_checkpoint(run, manifest, summary)
    current_hash = str(manifest["initial_architecture_hash"])
    post_mutation_checkpoints = 0
    mutation_timings: list[dict[str, float]] = []
    for mutation in summary["mutations"]:
        mutation_id = str(mutation["mutation_id"])
        if mutation["architecture_hash_before"] != current_hash:
            raise RuntimeError(f"broken mutation hash chain: {run.name}/{mutation_id}")
        mutation_events = [
            event for event in events if event.get("scope_id") == mutation_id
        ]
        if not mutation_events or mutation_events[0]["event_type"] != "STRUCTURE_PROPOSED":
            raise RuntimeError(f"missing proposal event: {run.name}/{mutation_id}")
        if mutation_events[0]["payload"]["architecture_hash_before"] != current_hash:
            raise RuntimeError(f"proposal event hash mismatch: {run.name}/{mutation_id}")
        expected_terminal = (
            "STRUCTURE_COMMITTED"
            if mutation["committed"]
            else "STRUCTURE_ROLLED_BACK"
        )
        terminal = mutation_events[-1]
        if terminal["event_type"] != expected_terminal:
            raise RuntimeError(f"wrong mutation terminal event: {run.name}/{mutation_id}")
        if terminal["payload"]["architecture_hash_after"] != mutation[
            "architecture_hash_after"
        ]:
            raise RuntimeError(f"terminal event hash mismatch: {run.name}/{mutation_id}")
        timing = {
            name: float(terminal["payload"].get(name, 0.0))
            for name in ("build_ms", "migration_ms", "shadow_ms", "commit_ms")
        }
        timing["total_ms"] = sum(timing.values())
        mutation_timings.append(timing)
        current_hash = str(mutation["architecture_hash_after"])
        state_name = str(mutation["state"]).lower()
        post_checkpoint = (
            run
            / "checkpoints"
            / f"step_{int(mutation['step']):06d}_{mutation_id}_{state_name}.pt"
        )
        if not post_checkpoint.is_file():
            raise RuntimeError(f"missing post-mutation checkpoint: {post_checkpoint}")
        _verify_checkpoint_payload(
            post_checkpoint,
            current_hash,
            str(manifest["config_hash"]),
            int(mutation["step"]),
        )
        post_mutation_checkpoints += 1
    config = _load_resolved_config(run / "resolved_config.yaml")
    mutation_dynamics = cast(list[dict[str, Any]], summary["mutation_dynamics"])
    gradient_ratios = [
        float(item["post_gradient_norm_mean"]) / float(item["pre_gradient_norm_mean"])
        for item in mutation_dynamics
        if item["pre_gradient_norm_mean"] not in {None, 0}
        and item["post_gradient_norm_mean"] is not None
    ]
    return {
        "run_id": run.name,
        "seed": seed,
        "condition": condition,
        "validation_accuracy": float(summary["validation"]["accuracy"]),
        "validation_loss": float(summary["validation"]["loss"]),
        "best_validation_accuracy": float(summary["best_validation_accuracy"]),
        "validation_auc": float(summary["validation_auc"]),
        "steps_to_threshold": summary["steps_to_accuracy_threshold"],
        "parameters": int(summary["final_parameters"]),
        "architecture_version": int(summary["final_architecture_version"]),
        "estimated_flops": float(summary["resources"]["estimated_flops"]),
        "gpu_seconds": float(summary["resources"]["gpu_time_seconds"]),
        "vram_peak_mib": float(summary["resources"]["vram_peak_bytes"]) / 2**20,
        "wall_seconds": float(summary["resources"]["wall_time_seconds"]),
        "mutation_count": len(summary["mutations"]),
        "mutation_commits": sum(bool(item["committed"]) for item in summary["mutations"]),
        "post_mutation_checkpoints_verified": post_mutation_checkpoints,
        "mutation_timings": mutation_timings,
        "loss_shocks": [
            float(item["loss_shock"])
            for item in mutation_dynamics
            if item["loss_shock"] is not None
        ],
        "gradient_norm_ratios": gradient_ratios,
        "recovery_steps": [
            int(item["steps_to_recovery"])
            for item in mutation_dynamics
            if item["steps_to_recovery"] is not None
        ],
        "seed_invariant_config_hash": _seed_invariant_config_hash(config),
        "dataset_hash": str(manifest["dataset_hash"]),
        "split_hash": str(manifest["split_hash"]),
        "device_name": str(manifest["device_name"]),
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "validation_accuracy",
        "validation_loss",
        "best_validation_accuracy",
        "validation_auc",
        "estimated_flops",
        "gpu_seconds",
        "vram_peak_mib",
        "wall_seconds",
    )
    result: dict[str, Any] = {
        "runs": records,
        **{key: _stats([float(record[key]) for record in records]) for key in keys},
        "steps_to_threshold": _stats(
            [
                float(record["steps_to_threshold"])
                for record in records
                if record["steps_to_threshold"]
            ]
        ),
    }
    shocks = [value for record in records for value in record["loss_shocks"]]
    ratios = [value for record in records for value in record["gradient_norm_ratios"]]
    recoveries = [value for record in records for value in record["recovery_steps"]]
    if shocks:
        result["mutation_loss_shock"] = _stats(shocks)
        result["post_pre_gradient_norm_ratio"] = _stats(ratios)
        result["steps_to_recovery"] = _stats([float(value) for value in recoveries])
        timings = [timing for record in records for timing in record["mutation_timings"]]
        result["mutation_overhead_ms"] = {
            key: _stats([float(timing[key]) for timing in timings])
            for key in ("build_ms", "migration_ms", "shadow_ms", "commit_ms", "total_ms")
        }
    return result


def _paired_comparisons(grouped: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    for condition, records in sorted(grouped.items()):
        if condition.startswith("STATIC_"):
            continue
        reference = (
            "STATIC_MATCHED_ADD_167"
            if condition == "ADD_BLOCK_ZERO"
            else "STATIC_MATCHED_160"
        )
        static = {record["seed"]: record for record in grouped[reference]}
        deltas = [
            float(record["validation_accuracy"])
            - float(static[record["seed"]]["validation_accuracy"])
            for record in records
        ]
        comparisons[condition] = {
            "reference": reference,
            "paired_final_accuracy_delta": _stats(deltas),
            "wins_ties_losses": {
                "wins": sum(delta > 0 for delta in deltas),
                "ties": sum(delta == 0 for delta in deltas),
                "losses": sum(delta < 0 for delta in deltas),
            },
        }
    return comparisons


def _equal_compute_brackets(
    runs_root: Path, grouped: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for condition, records in grouped.items():
        if condition.startswith("STATIC_"):
            continue
        reference = (
            "STATIC_MATCHED_ADD_167"
            if condition == "ADD_BLOCK_ZERO"
            else "STATIC_MATCHED_160"
        )
        static = {record["seed"]: record for record in grouped[reference]}
        for record in records:
            static_record = static[record["seed"]]
            frame = read_metrics(runs_root / static_record["run_id"] / "metrics").filter(
                (pl.col("split") == "validation") & (pl.col("metric_name") == "accuracy")
            ).sort("estimated_flops")
            points = frame.select(
                "global_step", "estimated_flops", "metric_value"
            ).to_dicts()
            target = float(record["estimated_flops"])
            lower = max(
                (point for point in points if point["estimated_flops"] <= target),
                default=None,
                key=lambda point: point["estimated_flops"],
            )
            upper = min(
                (point for point in points if point["estimated_flops"] >= target),
                default=None,
                key=lambda point: point["estimated_flops"],
            )
            result[condition].append(
                {
                    "seed": record["seed"],
                    "static_reference": reference,
                    "dynamic_final_accuracy": record["validation_accuracy"],
                    "dynamic_estimated_flops": target,
                    "static_lower_bracket": lower,
                    "static_upper_bracket": upper,
                    "compute_ratio_vs_static_full": target
                    / float(static_record["estimated_flops"]),
                }
            )
    return dict(result)


def _control_evidence(runs_root: Path, controls: dict[str, str]) -> dict[str, Any]:
    summaries = {
        name: _json(runs_root / run_id / "summary.json")
        for name, run_id in controls.items()
    }
    static_run = runs_root / controls["STATIC_SMALL_PHASE1_COMPATIBILITY"]
    exact_controls = {
        name: _model_tensors_equal(static_run, runs_root / controls[name])
        for name in (
            "WIDEN_PRUNE_ROUNDTRIP",
            "DAMAGING_PRUNE_ROLLBACK",
            "WIDEN_RANDOM_SHADOW_CONTROL",
        )
    }
    stress = summaries["STRUCTURAL_STRESS"]
    committed = [
        mutation
        for mutation in stress["mutations"]
        if mutation["committed"]
    ]
    stress_shadow = [cast(dict[str, Any], mutation["shadow"]) for mutation in committed]
    cnn_mutation = summaries["CNN_WIDEN_CALIBRATED"]["mutations"][0]
    bad_prune = summaries["DAMAGING_PRUNE_ROLLBACK"]["mutations"][0]
    random_widen = summaries["WIDEN_RANDOM_SHADOW_CONTROL"]["mutations"][0]
    return {
        "final_model_exactly_matches_static_small": exact_controls,
        "roundtrip_architecture_versions": summaries["WIDEN_PRUNE_ROUNDTRIP"][
            "final_architecture_version"
        ],
        "damaging_prune": {
            "committed": bad_prune["committed"],
            "state": bad_prune["state"],
            "reason": bad_prune["reason"],
            "prediction_agreement": bad_prune["shadow"]["prediction_agreement"],
            "max_abs_logit_delta": bad_prune["shadow"]["max_abs_logit_delta"],
        },
        "random_widen": {
            "committed": random_widen["committed"],
            "state": random_widen["state"],
            "reason": random_widen["reason"],
            "max_abs_logit_delta": random_widen["shadow"]["max_abs_logit_delta"],
        },
        "stress": {
            "commits": len(committed),
            "all_shadow_dry_steps_passed": all(
                shadow["optimization_dry_step"] == "PASSED" for shadow in stress_shadow
            ),
            "all_prediction_agreement_exact": all(
                shadow["prediction_agreement"] == 1.0 for shadow in stress_shadow
            ),
            "maximum_abs_logit_delta": max(
                float(shadow["max_abs_logit_delta"]) for shadow in stress_shadow
            ),
            "vram_peak_mib": float(stress["resources"]["vram_peak_bytes"]) / 2**20,
        },
        "cnn_calibrated": {
            "committed": cnn_mutation["committed"],
            "prediction_agreement": cnn_mutation["shadow"]["prediction_agreement"],
            "max_abs_logit_delta": cnn_mutation["shadow"]["max_abs_logit_delta"],
            "relative_logit_delta": cnn_mutation["shadow"]["relative_logit_delta"],
            "optimization_dry_step": cnn_mutation["shadow"]["optimization_dry_step"],
        },
    }


def audit(project_dir: Path, registry_path: Path) -> dict[str, Any]:
    registry = _json(registry_path)
    runs_root = project_dir / "runs"
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    for seed, conditions in registry["core_panel"].items():
        for condition, run_id in conditions.items():
            record = _record(runs_root / run_id, seed, condition)
            records.append(record)
            grouped[condition].append(record)

    control_records = [
        _record(
            runs_root / run_id,
            str(_json(runs_root / run_id / "summary.json")["seed_profile"]),
            str(_json(runs_root / run_id / "summary.json")["condition"]),
        )
        for run_id in registry["controls"].values()
    ]
    all_records = records + control_records
    dataset_hashes = sorted({record["dataset_hash"] for record in all_records})
    split_hashes = sorted({record["split_hash"] for record in all_records})
    devices = sorted({record["device_name"] for record in all_records})
    config_families = {
        condition: sorted({record["seed_invariant_config_hash"] for record in items})
        for condition, items in grouped.items()
    }
    if any(len(hashes) != 1 for hashes in config_families.values()):
        raise RuntimeError("a core condition changed configuration across seeds")

    phase1_registry_path = (registry_path.parent / registry["phase1_registry"]).resolve()
    phase1_registry = _json(phase1_registry_path)
    phase1_runs = phase1_registry_path.parents[2] / "runs"
    p1_small_id = phase1_registry["seeds"]["seed_a"]["SUP_STATIC_SMALL"]
    compatibility = _phase1_compatibility(
        phase1_runs / p1_small_id,
        runs_root / registry["controls"]["STATIC_SMALL_PHASE1_COMPATIBILITY"],
    )
    phase1_baselines: dict[str, Any] = {}
    for experiment in ("SUP_STATIC_SMALL", "SUP_STATIC_LARGE", "SUP_STATIC_CNN_SEED"):
        values = []
        losses = []
        for conditions in phase1_registry["seeds"].values():
            summary = _json(phase1_runs / conditions[experiment] / "summary.json")
            values.append(float(summary["validation"]["accuracy"]))
            losses.append(float(summary["validation"]["loss"]))
        phase1_baselines[experiment] = {
            "validation_accuracy": _stats(values),
            "validation_loss": _stats(losses),
        }

    calibration_rejections: dict[str, Any] = {}
    for name, run_id in registry["calibration_rejections"].items():
        summary = _json(runs_root / run_id / "summary.json")
        mutation = summary["mutations"][0]
        calibration_rejections[name] = {
            "run_id": run_id,
            "state": mutation["state"],
            "reason": mutation["reason"],
            "max_abs_logit_delta": mutation["shadow"]["max_abs_logit_delta"],
            "prediction_agreement": mutation["shadow"]["prediction_agreement"],
        }

    return {
        "audit": {
            "registered_core_runs": len(records),
            "registered_control_runs": len(control_records),
            "all_runs_completed": True,
            "all_final_checkpoints_reconstructed": True,
            "all_post_mutation_checkpoints_reconstructed": True,
            "all_architecture_histories_verified": True,
            "all_event_hash_chains_verified": True,
            "post_mutation_checkpoints_verified": sum(
                int(record["post_mutation_checkpoints_verified"])
                for record in all_records
            ),
            "sealed_test_metric_rows": 0,
            "dataset_hashes": dataset_hashes,
            "split_hashes": split_hashes,
            "devices": devices,
            "seed_invariant_config_families": config_families,
        },
        "phase1_compatibility": compatibility,
        "phase1_baselines": phase1_baselines,
        "core_conditions": {
            condition: _aggregate(items) for condition, items in sorted(grouped.items())
        },
        "paired_vs_static_matched_160": _paired_comparisons(grouped),
        "equal_compute_validation_brackets": _equal_compute_brackets(runs_root, grouped),
        "controls": _control_evidence(runs_root, registry["controls"]),
        "calibration_rejections": calibration_rejections,
    }


def main() -> int:
    args = _parser().parse_args()
    result = audit(args.project_dir.resolve(), args.registry.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(output)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
