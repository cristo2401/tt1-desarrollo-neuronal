"""Segunda pasada: inferencia única y sellada sobre validation."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, cast

import torch

from neurodev_phase365.experiments.acquisition import evaluate, load_config, load_families
from neurodev_phase365.io import load_checkpoint, read_json, sha256_file, write_json
from neurodev_phase365.models import tensor_state_sha256


def execute_frozen_inference(
    marker_path: Path,
    output: Path,
    project: Path,
    device: torch.device,
) -> dict[str, Any]:
    marker = read_json(marker_path)
    if int(marker["validation_access_count"]) != 0:
        raise RuntimeError("Phase 3.65 validation is single-use and was already opened")
    registry_path = Path(str(marker["registry"]))
    if sha256_file(registry_path) != marker["registry_sha256"]:
        raise ValueError("registry changed after freeze")
    marker["validation_access_count"] = 1
    marker["validation_opened_at_unix"] = time.time()
    write_json(marker_path, marker)

    registry = read_json(registry_path)
    config = load_config(project / "configs" / "canonical.json")
    families = load_families(config, project)
    sequence = [str(item) for item in config["sequence"]]
    rows: list[dict[str, Any]] = []
    for key, raw in sorted(cast(dict[str, Any], registry["runs"]).items()):
        entry = cast(dict[str, Any], raw)
        run = Path(str(entry["run_dir"]))
        checkpoint_matrix: list[list[float]] = []
        for stage in range(len(sequence)):
            model, _ = load_checkpoint(run / "checkpoints" / f"after_stage_{stage:02d}.pt", device)
            checkpoint_matrix.append(
                [
                    evaluate(model, families[name], "validation", device).balanced_accuracy
                    for name in sequence[: stage + 1]
                ]
            )
        model, _ = load_checkpoint(run / "final.pt", device)
        before_hash = tensor_state_sha256(
            {name: value.detach().cpu() for name, value in model.state_dict().items()}
        )
        orders = {
            "original": sequence,
            "reverse": list(reversed(sequence)),
            "random": random.Random(int(entry["seed"]) + 365).sample(sequence, len(sequence)),
        }
        order_metrics: dict[str, dict[str, float]] = {}
        for order_name, order in orders.items():
            order_metrics[order_name] = {
                name: evaluate(model, families[name], "validation", device).balanced_accuracy
                for name in order
            }
        after_hash = tensor_state_sha256(
            {name: value.detach().cpu() for name, value in model.state_dict().items()}
        )
        delta = max(
            abs(order_metrics["original"][name] - order_metrics[variant][name])
            for name in sequence
            for variant in ("reverse", "random")
        )
        if delta > 1e-8 or before_hash != after_hash:
            raise RuntimeError(f"inference invariance failed for {key}")
        rows.append(
            {
                "key": key,
                "seed": entry["seed"],
                "condition": entry["condition"],
                "checkpoint_validation_matrix": checkpoint_matrix,
                "final_order_metrics": order_metrics,
                "maximum_order_delta": delta,
                "state_unchanged": before_hash == after_hash,
            }
        )
        print(f"[3.65 frozen] {key} done", flush=True)
    payload = {
        "schema_version": "3.65.0",
        "task_aware": True,
        "split": "validation",
        "runs": rows,
    }
    write_json(output, payload)
    marker = read_json(marker_path)
    marker["validation_result_sha256"] = sha256_file(output)
    marker["validation_completed_at_unix"] = time.time()
    write_json(marker_path, marker)
    return payload
