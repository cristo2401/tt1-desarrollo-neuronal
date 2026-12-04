"""Congelación y apertura única del holdout de memoria Phase 3.6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch

from neurodev_phase36.data import ContinualStream
from neurodev_phase36.experiments.acquisition import evaluate_task
from neurodev_phase36.io import load_checkpoint, sha256_file, write_json
from neurodev_phase36.metrics import memory_metrics

EXPECTED_RUNS = 60


def freeze_registry(registry_path: Path, output_dir: Path) -> Path:
    registry = cast(dict[str, Any], json.loads(registry_path.read_text(encoding="utf-8")))
    runs = cast(dict[str, Any], registry.get("runs", {}))
    if len(runs) != EXPECTED_RUNS:
        raise ValueError(f"freeze requires {EXPECTED_RUNS} canonical runs, found {len(runs)}")
    source_hashes: set[str] = set()
    protocol_hashes: set[str] = set()
    for key, raw in runs.items():
        entry = cast(dict[str, Any], raw)
        run_dir = Path(str(entry["run_dir"]))
        summary_path = run_dir / "summary.json"
        if sha256_file(summary_path) != entry["summary_sha256"]:
            raise ValueError(f"summary hash mismatch for {key}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if summary["validation_accessed"] or manifest["validation_accessed"]:
            raise ValueError(f"premature validation access in {key}")
        if not summary["checkpoint_restore_verified"] or summary["nonfinite_events"]:
            raise ValueError(f"technical integrity failure in {key}")
        source_hashes.add(str(manifest["source_tree_sha256"]))
        protocol_hashes.add(str(manifest["protocol_sha256"]))
    if len(source_hashes) != 1 or len(protocol_hashes) != 1:
        raise ValueError("canonical runs did not share source/protocol hashes")
    marker = output_dir / "PHASE36_FROZEN.json"
    write_json(
        marker,
        {
            "schema_version": "3.6.0",
            "status": "PHASE36_ACQUISITION_FROZEN_VALIDATION_SEALED",
            "registry": str(registry_path.resolve()),
            "registry_sha256": sha256_file(registry_path),
            "run_count": len(runs),
            "source_tree_sha256": next(iter(source_hashes)),
            "protocol_sha256": next(iter(protocol_hashes)),
            "validation_open_count": 0,
        },
    )
    return marker


def preflight(marker_path: Path) -> dict[str, Any]:
    marker = cast(dict[str, Any], json.loads(marker_path.read_text(encoding="utf-8")))
    if marker["status"] != "PHASE36_ACQUISITION_FROZEN_VALIDATION_SEALED":
        raise PermissionError("Phase 3.6 marker is not ready")
    if int(marker["validation_open_count"]) != 0:
        raise PermissionError("Phase 3.6 validation was already opened")
    registry = Path(str(marker["registry"]))
    if sha256_file(registry) != marker["registry_sha256"]:
        raise ValueError("registry changed after freeze")
    return marker


def execute_frozen_inference(
    marker_path: Path, output_path: Path, project_dir: Path, device: torch.device
) -> Path:
    marker = preflight(marker_path)
    marker["validation_open_count"] = 1
    marker["status"] = "PHASE36_VALIDATION_OPENED_ONCE"
    write_json(marker_path, marker)
    registry = cast(
        dict[str, Any], json.loads(Path(str(marker["registry"])).read_text(encoding="utf-8"))
    )
    rows: dict[str, Any] = {}
    for key, raw in cast(dict[str, Any], registry["runs"]).items():
        entry = cast(dict[str, Any], raw)
        run_dir = Path(str(entry["run_dir"]))
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        config = cast(
            dict[str, Any],
            torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)["config"],
        )
        manifest_path = _resolve(project_dir, str(config["source_manifest"]))
        stream = ContinualStream.load(
            str(config["stream"]),
            manifest_path,
            task_count=int(config["tasks"]),
            seed=int(config["runtime"]["seed"]),
        )
        matrix: list[list[float]] = []
        for task_id in range(len(stream.tasks)):
            checkpoint = run_dir / "checkpoints" / f"after_task_{task_id:02d}.pt"
            model, _ = load_checkpoint(checkpoint, device)
            matrix.append(
                [
                    evaluate_task(model, stream, task, "validation", device).balanced_accuracy
                    for task in stream.tasks
                ]
            )
        final_model, _ = load_checkpoint(run_dir / "final.pt", device)
        orders = {
            "original": list(range(len(stream.tasks))),
            "reverse": list(reversed(range(len(stream.tasks)))),
            "random": _random_order(len(stream.tasks), int(config["runtime"]["seed"])),
        }
        order_scores: dict[str, list[float]] = {}
        for name, order in orders.items():
            scores = [0.0] * len(stream.tasks)
            for task_id in order:
                scores[task_id] = evaluate_task(
                    final_model, stream, stream.tasks[task_id], "validation", device
                ).balanced_accuracy
            order_scores[name] = scores
        order_delta = max(
            abs(before - after)
            for before, after in zip(
                order_scores["original"], order_scores["reverse"], strict=True
            )
        )
        order_delta = max(
            order_delta,
            max(
                abs(before - after)
                for before, after in zip(
                    order_scores["original"], order_scores["random"], strict=True
                )
            ),
        )
        if order_delta > 1e-8:
            raise RuntimeError(f"inference order changed state for {key}: {order_delta}")
        rows[str(key)] = {
            "stream": summary["stream"],
            "condition": summary["condition"],
            "seed": summary["seed"],
            "validation_matrix": matrix,
            "memory_metrics_validation": memory_metrics(
                matrix, 1.0 / stream.classes
            ).to_dict(),
            "final_order_scores": order_scores,
            "maximum_order_delta": order_delta,
        }
    write_json(
        output_path,
        {
            "schema_version": "3.6.0",
            "status": "PHASE36_FROZEN_INFERENCE_COMPLETED_ONCE",
            "registry_sha256": marker["registry_sha256"],
            "runs": rows,
        },
    )
    return output_path


def _random_order(tasks: int, seed: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed + 360_065)
    return [int(item) for item in torch.randperm(tasks, generator=generator).tolist()]


def _resolve(project: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()
