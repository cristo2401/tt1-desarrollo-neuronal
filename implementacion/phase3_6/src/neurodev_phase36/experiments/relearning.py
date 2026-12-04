"""Tercera pasada: recuperación independiente desde memoria y desde cero."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from neurodev_phase36.data import ContinualStream, ContinualTask, IndexBatchStream
from neurodev_phase36.experiments.acquisition import evaluate_task
from neurodev_phase36.io import load_checkpoint, write_json
from neurodev_phase36.models import (
    ExpandableBranchMLP,
    build_from_architecture,
    clone_model,
)

RELEARN_CONDITIONS = {"ADAPTIVE_PRUNE", "ADAPTIVE_GROW_ONLY"}
ARMS = ("RETAINED", "SCRATCH_SMALL", "SCRATCH_SAME_ANATOMY")


def execute_relearning_registry(
    registry_path: Path,
    output_path: Path,
    project_dir: Path,
    device: torch.device,
    *,
    resume: bool,
) -> Path:
    registry = cast(dict[str, Any], json.loads(registry_path.read_text(encoding="utf-8")))
    output: dict[str, Any]
    if resume and output_path.is_file():
        output = cast(dict[str, Any], json.loads(output_path.read_text(encoding="utf-8")))
    else:
        output = {"schema_version": "3.6.0", "status": "IN_PROGRESS", "runs": {}}
    completed = cast(dict[str, Any], output.setdefault("runs", {}))
    for key, raw in cast(dict[str, Any], registry["runs"]).items():
        entry = cast(dict[str, Any], raw)
        if str(entry["condition"]) not in RELEARN_CONDITIONS or key in completed:
            continue
        run_dir = Path(str(entry["run_dir"]))
        final_model, payload = load_checkpoint(run_dir / "final.pt", device)
        config = cast(dict[str, Any], payload["config"])
        stream = ContinualStream.load(
            str(config["stream"]),
            _resolve(project_dir, str(config["source_manifest"])),
            task_count=int(config["tasks"]),
            seed=int(config["runtime"]["seed"]),
        )
        matrix = cast(list[list[float]], payload["acquisition_matrix"])
        task_results: list[dict[str, Any]] = []
        for task in stream.tasks:
            original = float(matrix[task.task_id][task.task_id])
            arm_results: dict[str, Any] = {}
            for arm_index, arm in enumerate(ARMS):
                torch.manual_seed(int(config["runtime"]["seed"]) + task.task_id * 100 + arm_index)
                model = _arm_model(arm, final_model, config, device)
                arm_results[arm] = _recover(
                    model,
                    stream,
                    task,
                    config,
                    original,
                    device,
                    seed=int(config["runtime"]["seed"]) + task.task_id * 10_000,
                )
            savings: dict[str, float | None] = {}
            savings_same: dict[str, float | None] = {}
            for target in config["relearning"]["targets"]:
                label = _target_label(float(target))
                retained = arm_results["RETAINED"]["steps_to_target"][label]
                scratch = arm_results["SCRATCH_SMALL"]["steps_to_target"][label]
                scratch_same = arm_results["SCRATCH_SAME_ANATOMY"]["steps_to_target"][label]
                savings[label] = _savings(retained, scratch)
                savings_same[label] = _savings(retained, scratch_same)
            task_results.append(
                {
                    "task_id": task.task_id,
                    "classes": list(task.classes),
                    "original_acquisition_score": original,
                    "arms": arm_results,
                    "relearning_savings_vs_scratch_small": savings,
                    "relearning_savings_vs_scratch_same_anatomy": savings_same,
                }
            )
            print(
                f"[relearn {config['stream']}/{entry['condition']} seed={entry['seed']}] "
                f"task={task.task_id + 1}/{len(stream.tasks)} "
                f"retained95={arm_results['RETAINED']['steps_to_target']['95%']} "
                f"scratch95={arm_results['SCRATCH_SMALL']['steps_to_target']['95%']}",
                flush=True,
            )
        completed[str(key)] = {
            "stream": entry["stream"],
            "condition": entry["condition"],
            "seed": entry["seed"],
            "tasks": task_results,
            "validation_accessed": False,
        }
        write_json(output_path, output)
    output["status"] = "PHASE36_RELEARNING_COMPLETED_DEVELOPMENT_ONLY"
    write_json(output_path, output)
    return output_path


def _arm_model(
    arm: str,
    final_model: ExpandableBranchMLP,
    config: dict[str, Any],
    device: torch.device,
) -> ExpandableBranchMLP:
    if arm == "RETAINED":
        return clone_model(final_model, device)
    if arm == "SCRATCH_SMALL":
        return ExpandableBranchMLP(
            final_model.input_features,
            int(config["model"]["core_width"]),
            final_model.classes,
        ).to(device)
    if arm == "SCRATCH_SAME_ANATOMY":
        return build_from_architecture(final_model.architecture()).to(device)
    raise ValueError(f"unknown recovery arm {arm}")


def _recover(
    model: ExpandableBranchMLP,
    stream: ContinualStream,
    task: ContinualTask,
    config: dict[str, Any],
    original_score: float,
    device: torch.device,
    *,
    seed: int,
) -> dict[str, Any]:
    maximum_steps = int(config["relearning"]["maximum_steps"])
    interval = int(config["relearning"]["evaluation_interval"])
    targets = [float(item) for item in config["relearning"]["targets"]]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    batches = IndexBatchStream(task.indices["train"], int(config["training"]["batch_size"]), seed)
    curve: list[dict[str, float | int]] = []
    reached: dict[str, int | None] = {_target_label(target): None for target in targets}
    macs = 0
    for step in range(maximum_steps + 1):
        if step % interval == 0:
            evaluation = evaluate_task(model, stream, task, "development", device)
            curve.append(
                {
                    "step": step,
                    "balanced_accuracy": evaluation.balanced_accuracy,
                    "loss": evaluation.loss,
                }
            )
            for target in targets:
                label = _target_label(target)
                threshold = target * original_score
                if reached[label] is None and evaluation.balanced_accuracy >= threshold:
                    reached[label] = step
        if step == maximum_steps:
            break
        indices = batches.next_indices()
        observations = stream.observations(indices).to(device)
        labels = stream.labels(indices).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(observations), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite relearning loss")
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["training"]["gradient_clip_norm"])
        )
        optimizer.step()
        macs += 3 * model.forward_macs_per_example * len(labels)
    return {
        "steps_to_target": reached,
        "curve": curve,
        "training_macs": macs,
        "parameters": model.active_parameters,
        "architecture": model.architecture(),
    }


def _target_label(target: float) -> str:
    return f"{round(100 * target):d}%"


def _savings(retained: int | None, scratch: int | None) -> float | None:
    if retained is None or scratch is None or scratch <= 0:
        return None
    return 1.0 - retained / scratch


def _resolve(project: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()
