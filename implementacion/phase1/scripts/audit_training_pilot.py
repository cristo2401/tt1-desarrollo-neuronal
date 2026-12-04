#!/usr/bin/env python3
"""Audit a registered Phase 1 pilot and print machine-readable aggregate evidence."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from neurodev.observability.metric_store import read_metrics


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--registry", type=Path, required=True)
    return parser


def _mean_stdev(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sample_stdev": statistics.stdev(values),
    }


def audit(project_dir: Path, registry_path: Path) -> dict[str, Any]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    runs_root = project_dir / "runs"
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dataset_hashes: set[str] = set()
    split_hashes: set[str] = set()
    sealed_metric_rows = 0

    for seed_name, experiments in registry["seeds"].items():
        for experiment_id, run_id in experiments.items():
            run = runs_root / run_id
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            events = [
                json.loads(line)
                for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            metrics = read_metrics(run / "metrics")
            checkpoints = sorted((run / "checkpoints").glob("step_*.pt"))
            if not checkpoints:
                raise RuntimeError(f"{run_id} has no checkpoints")
            final_checkpoint = torch.load(
                checkpoints[-1], map_location="cpu", weights_only=False
            )
            max_step = int(metrics["global_step"].max())
            if manifest["experiment_id"] != experiment_id:
                raise RuntimeError(f"experiment mismatch in {run_id}")
            if events[-1]["event_type"] != "RUN_FINISHED":
                raise RuntimeError(f"{run_id} did not finish cleanly")
            if any(event["event_type"] == "RUN_FAILED" for event in events):
                raise RuntimeError(f"{run_id} contains RUN_FAILED")
            if int(final_checkpoint["global_step"]) != max_step:
                raise RuntimeError(f"final checkpoint step mismatch in {run_id}")
            if final_checkpoint["architecture_hash"] != manifest["architecture_hash_initial"]:
                raise RuntimeError(f"architecture hash mismatch in {run_id}")
            if final_checkpoint["config_hash"] != manifest["config_hash"]:
                raise RuntimeError(f"config hash mismatch in {run_id}")

            splits = set(metrics["split"].unique().to_list())
            sealed_metric_rows += metrics.filter(metrics["split"] == "sealed_test").height
            if not splits <= {"train", "validation"}:
                raise RuntimeError(f"unauthorized metric split in {run_id}: {sorted(splits)}")
            dataset_hashes.add(str(manifest["dataset_hash"]))
            split_hashes.add(str(manifest["split_hash"]))

            record: dict[str, Any] = {
                "seed": seed_name,
                "run_id": run_id,
                "steps": max_step,
                "parameters": int(metrics["params_total"].max()),
                "vram_peak_mib": float(metrics["vram_peak_bytes"].max()) / 2**20,
                "gpu_seconds": float(metrics["gpu_time_seconds"].max()),
                "wall_seconds": float(metrics["wall_time_seconds"].max()),
                "final_checkpoint": checkpoints[-1].name,
            }
            if "validation" in summary:
                record["validation_accuracy"] = float(summary["validation"]["accuracy"])
                record["validation_loss"] = float(summary["validation"]["loss"])
            else:
                record["final_average_accuracy"] = float(summary["final_average_accuracy"])
                record["average_forgetting"] = float(summary["average_forgetting"])
            grouped[experiment_id].append(record)

    exact_left, exact_right = (runs_root / item for item in registry["exact_repeat"])
    metric_columns = [
        "global_step",
        "epoch",
        "task_id",
        "trained_through_task",
        "split",
        "metric_name",
        "metric_value",
    ]
    left_metrics = read_metrics(exact_left / "metrics").select(metric_columns)
    right_metrics = read_metrics(exact_right / "metrics").select(metric_columns)
    left_checkpoint = torch.load(
        sorted((exact_left / "checkpoints").glob("step_*.pt"))[-1],
        map_location="cpu",
        weights_only=False,
    )
    right_checkpoint = torch.load(
        sorted((exact_right / "checkpoints").glob("step_*.pt"))[-1],
        map_location="cpu",
        weights_only=False,
    )
    tensors_exact = all(
        torch.equal(tensor, right_checkpoint["model_state"][name])
        for name, tensor in left_checkpoint["model_state"].items()
    )

    aggregates: dict[str, Any] = {}
    for experiment_id, records in sorted(grouped.items()):
        aggregate: dict[str, Any] = {"runs": records}
        if "validation_accuracy" in records[0]:
            aggregate["validation_accuracy"] = _mean_stdev(
                [record["validation_accuracy"] for record in records]
            )
            aggregate["validation_loss"] = _mean_stdev(
                [record["validation_loss"] for record in records]
            )
        else:
            aggregate["final_average_accuracy"] = _mean_stdev(
                [record["final_average_accuracy"] for record in records]
            )
            aggregate["average_forgetting"] = _mean_stdev(
                [record["average_forgetting"] for record in records]
            )
        aggregates[experiment_id] = aggregate

    return {
        "audit": {
            "registered_runs": sum(len(items) for items in registry["seeds"].values()),
            "dataset_hashes": sorted(dataset_hashes),
            "split_hashes": sorted(split_hashes),
            "sealed_test_metric_rows": sealed_metric_rows,
            "all_runs_completed": True,
            "all_final_checkpoints_match": True,
        },
        "exact_repeat": {
            "metrics_exact": left_metrics.equals(right_metrics),
            "checkpoint_model_tensors_exact": tensors_exact,
            "checkpoint_step": int(left_checkpoint["global_step"]),
        },
        "experiments": aggregates,
    }


def main() -> int:
    args = _parser().parse_args()
    result = audit(args.project_dir.resolve(), args.registry.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
