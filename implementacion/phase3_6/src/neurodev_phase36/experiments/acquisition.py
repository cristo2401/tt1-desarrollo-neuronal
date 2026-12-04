"""Primera pasada: adquisición secuencial, crecimiento, poda y matriz de memoria."""

from __future__ import annotations

import os
import platform
import socket
import time
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.core.ids import new_run_id
from neurodev.core.specs import SeedSpec
from neurodev.training.reproducibility import configure_reproducibility
from omegaconf import OmegaConf
from torch import Tensor, nn

from neurodev_phase36.controller import MemoryGrowthController
from neurodev_phase36.data import ContinualStream, ContinualTask, IndexBatchStream
from neurodev_phase36.io import save_checkpoint, sha256_file, source_tree_hash, write_json
from neurodev_phase36.metrics import Evaluation, classification_metrics, memory_metrics
from neurodev_phase36.models import ExpandableBranchMLP, tensor_state_sha256

CONDITIONS = ("ADAPTIVE_PRUNE", "ADAPTIVE_GROW_ONLY", "STATIC_SMALL", "STATIC_LARGE")


def load_config(path: Path, overrides: tuple[str, ...] = ()) -> dict[str, Any]:
    config = OmegaConf.load(path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    return cast(dict[str, Any], OmegaConf.to_container(config, resolve=True))


def validate_config(config: dict[str, Any], project_dir: Path) -> ContinualStream:
    if str(config.get("schema_version")) != "3.6.0":
        raise ValueError("Phase 3.6 requires schema 3.6.0")
    if str(config.get("condition")) not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    manifest = _resolve(project_dir, str(config["source_manifest"]))
    stream = ContinualStream.load(
        str(config["stream"]),
        manifest,
        task_count=int(config["tasks"]),
        seed=int(config["runtime"]["seed"]),
    )
    widths = tuple(int(item) for item in config["model"]["branch_widths"])
    if tuple(sorted(widths)) != widths or len(set(widths)) != len(widths):
        raise ValueError("branch widths must be strictly increasing")
    training = config["training"]
    diagnostic = int(training["diagnostic_interval"])
    report = int(training["report_interval"])
    if min(diagnostic, report) <= 0 or report % diagnostic:
        raise ValueError("report interval must be a positive diagnostic multiple")
    return stream


def execute_acquisition(config: dict[str, Any], project_dir: Path) -> Path:
    stream = validate_config(config, project_dir)
    condition = str(config["condition"])
    seed = int(config["runtime"]["seed"])
    device = torch.device(str(config["runtime"]["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    configure_reproducibility(
        SeedSpec(seed, seed + 1, seed + 2, seed + 3, seed + 4), deterministic=True
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = ExpandableBranchMLP(
        stream.input_features,
        int(config["model"]["core_width"]),
        stream.classes,
    ).to(device)
    if condition == "STATIC_LARGE":
        for width in config["model"]["branch_widths"]:
            _, branch = model.add_branch(int(width), -1)
            branch.to(device)
    optimizer: torch.optim.Optimizer = _new_optimizer(model, config)
    controller = _controller(config)
    run_id = str(new_run_id())
    run_dir = _resolve(project_dir, str(config["logging"]["runs_dir"])) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    (run_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(config), resolve=True), encoding="utf-8"
    )
    manifest_path = _resolve(project_dir, str(config["source_manifest"]))
    manifest = {
        "schema_version": "3.6.0",
        "run_id": run_id,
        "stream": stream.name,
        "condition": condition,
        "seed": seed,
        "device": str(device),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mamba_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "source_tree_sha256": source_tree_hash(project_dir),
        "protocol_sha256": sha256_file(project_dir / "docs" / "PROTOCOL.md"),
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "class_order": list(stream.class_order),
        "validation_accessed": False,
        "architecture_initial": model.architecture(),
    }
    write_json(run_dir / "manifest.json", manifest)

    acquisition_matrix: list[list[float]] = []
    task_rows: list[dict[str, Any]] = []
    growth_events: list[dict[str, Any]] = []
    prune_events: list[dict[str, Any]] = []
    tombstones: list[dict[str, Any]] = []
    training_macs = 0
    parameter_steps = 0
    total_optimizer_steps = 0
    nonfinite_events = 0
    max_function_delta = 0.0
    started = time.perf_counter()

    for task in stream.tasks:
        controller.start_task(task.task_id)
        batch_stream = IndexBatchStream(
            task.indices["train"],
            int(config["training"]["batch_size"]),
            seed + 1_000 * (task.task_id + 1),
        )
        loss_ema = 0.0
        metric_ema = 0.0
        initialized = False
        task_trace: list[dict[str, Any]] = []
        task_started = time.perf_counter()
        for local_step in range(1, int(config["training"]["steps_per_task"]) + 1):
            indices = batch_stream.next_indices()
            observations = stream.observations(indices).to(device, non_blocking=True)
            targets = stream.labels(indices).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(observations)
            loss = nn.functional.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                nonfinite_events += 1
                raise FloatingPointError(
                    f"non-finite loss in task {task.task_id} step {local_step}"
                )
            loss.backward()  # type: ignore[no-untyped-call]
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["training"]["gradient_clip_norm"])
            )
            if not torch.isfinite(gradient_norm):
                nonfinite_events += 1
                raise FloatingPointError("non-finite gradient")
            optimizer.step()
            total_optimizer_steps += 1
            raw_metric = _batch_balanced_accuracy(logits, targets, stream.classes)
            raw_loss = float(loss.detach().item())
            if not initialized:
                loss_ema, metric_ema, initialized = raw_loss, raw_metric, True
            else:
                loss_ema = 0.97 * loss_ema + 0.03 * raw_loss
                metric_ema = 0.97 * metric_ema + 0.03 * raw_metric
            batch_size = len(targets)
            training_macs += 3 * model.forward_macs_per_example * batch_size
            parameter_steps += model.active_parameters

            diagnostic_interval = int(config["training"]["diagnostic_interval"])
            if local_step % diagnostic_interval == 0:
                development = evaluate_task(model, stream, task, "development", device)
                retention_pressure = _previous_task_retention_pressure(
                    model, stream, acquisition_matrix, task.task_id, device
                )
                diagnostic = controller.diagnose(
                    local_step=local_step,
                    train_metric_ema=metric_ema,
                    development_loss=development.loss,
                    development_metric=development.balanced_accuracy,
                    previous_task_retention_pressure=retention_pressure,
                )
                event = {"event": "TRIGGER_DIAGNOSTIC", **diagnostic.to_dict()}
                task_trace.append(event)
                if condition.startswith("ADAPTIVE") and diagnostic.grow:
                    width = controller.commit_growth(local_step)
                    added_parameters = (
                        width * (stream.input_features + stream.classes + 1) + stream.classes
                    )
                    if model.active_parameters + added_parameters > int(
                        config["model"]["hard_parameter_cap"]
                    ):
                        growth_events.append(
                            {
                                "task_id": task.task_id,
                                "local_step": local_step,
                                "width": width,
                                "committed": False,
                                "reason": "PARAMETER_CAP",
                            }
                        )
                    else:
                        probe = stream.observations(task.indices["development"][:128]).to(device)
                        with torch.inference_mode():
                            before = model(probe).detach().clone()
                        spec, branch = model.add_branch(width, task.task_id)
                        branch.to(device)
                        optimizer.add_param_group({"params": list(branch.parameters())})
                        with torch.inference_mode():
                            after = model(probe)
                        delta = float((before - after).abs().max().item())
                        max_function_delta = max(max_function_delta, delta)
                        if delta > 1e-7:
                            raise RuntimeError(f"branch insertion changed logits by {delta}")
                        growth_events.append(
                            {
                                "task_id": task.task_id,
                                "local_step": local_step,
                                "width": width,
                                "branch": spec.to_dict(),
                                "committed": True,
                                "function_delta": delta,
                                "parameters_after": model.active_parameters,
                            }
                        )

            report_interval = int(config["training"]["report_interval"])
            if local_step % report_interval == 0:
                development = evaluate_task(model, stream, task, "development", device)
                row = {
                    "event": "TASK_PROGRESS",
                    "task_id": task.task_id,
                    "local_step": local_step,
                    "development": development.to_dict(),
                    "train_loss_ema": loss_ema,
                    "train_metric_ema": metric_ema,
                    "generalization_gap": metric_ema - development.balanced_accuracy,
                    "architecture": model.architecture(),
                }
                task_trace.append(row)
                print(
                    f"[{stream.name}/{condition} seed={seed}] "
                    f"task={task.task_id + 1}/{len(stream.tasks)} "
                    f"step={local_step} dev={development.balanced_accuracy:.3f} "
                    f"branches={len(model.branches)} params={model.active_parameters:,}",
                    flush=True,
                )

        pre_prune = evaluate_matrix(model, stream, "development", device)
        if condition == "ADAPTIVE_PRUNE":
            optimizer, events, removed = _prune_transactionally(
                model, optimizer, config, stream, task.task_id, device
            )
            prune_events.extend(events)
            tombstones.extend(removed)
        post_prune = evaluate_matrix(model, stream, "development", device)
        acquisition_matrix.append(post_prune)
        task_row = {
            "task_id": task.task_id,
            "classes": list(task.classes),
            "wall_seconds": time.perf_counter() - task_started,
            "pre_prune_matrix_row": pre_prune,
            "post_prune_matrix_row": post_prune,
            "architecture": model.architecture(),
            "trace": task_trace,
        }
        task_rows.append(task_row)
        write_json(run_dir / f"task_{task.task_id:02d}.json", task_row)
        save_checkpoint(
            run_dir / "checkpoints" / f"after_task_{task.task_id:02d}.pt",
            model,
            config=config,
            class_order=stream.class_order,
            task_id=task.task_id,
            acquisition_matrix=acquisition_matrix,
            tombstones=tombstones,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - started
    metrics = memory_metrics(acquisition_matrix, 1.0 / stream.classes)
    final_checkpoint = run_dir / "final.pt"
    save_checkpoint(
        final_checkpoint,
        model,
        config=config,
        class_order=stream.class_order,
        task_id=len(stream.tasks) - 1,
        acquisition_matrix=acquisition_matrix,
        tombstones=tombstones,
    )
    restored_model, _ = _restore_for_verification(final_checkpoint, device)
    probe_indices = stream.tasks[0].indices["development"][:128]
    probe = stream.observations(probe_indices).to(device)
    with torch.inference_mode():
        restore_delta = float((model(probe) - restored_model(probe)).abs().max().item())
    if restore_delta > 1e-7:
        raise RuntimeError("checkpoint restore changed predictions")
    initial_architecture = cast(dict[str, Any], manifest["architecture_initial"])
    summary = {
        "schema_version": "3.6.0",
        "status": "ACQUISITION_COMPLETED_VALIDATION_SEALED",
        "run_id": run_id,
        "stream": stream.name,
        "condition": condition,
        "seed": seed,
        "tasks": len(stream.tasks),
        "optimizer_steps": total_optimizer_steps,
        "wall_seconds": wall_seconds,
        "gpu_seconds": wall_seconds if device.type == "cuda" else 0.0,
        "training_macs_total": training_macs,
        "parameter_steps_total": parameter_steps,
        "architecture_final": model.architecture(),
        "parameters_peak": max(
            [int(initial_architecture["parameters"])]
            + [int(item.get("parameters_after", 0)) for item in growth_events]
        ),
        "growth_events": growth_events,
        "growth_count": sum(bool(item["committed"]) for item in growth_events),
        "prune_events": prune_events,
        "prune_count": sum(bool(item["committed"]) for item in prune_events),
        "tombstones": tombstones,
        "acquisition_matrix_development": acquisition_matrix,
        "memory_metrics_development": metrics.to_dict(),
        "task_rows": task_rows,
        "max_function_delta": max_function_delta,
        "checkpoint_restore_delta": restore_delta,
        "checkpoint_restore_verified": True,
        "nonfinite_events": nonfinite_events,
        "validation_accessed": False,
        "vram_peak_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        ),
    }
    write_json(run_dir / "summary.json", summary)
    return run_dir


def evaluate_task(
    model: ExpandableBranchMLP,
    stream: ContinualStream,
    task: ContinualTask,
    split: str,
    device: torch.device,
) -> Evaluation:
    indices = task.indices[split]
    was_training = model.training
    model.eval()
    predictions: list[Tensor] = []
    targets_all: list[Tensor] = []
    loss_total = 0.0
    with torch.inference_mode():
        for offset in range(0, len(indices), 1024):
            batch = indices[offset : offset + 1024]
            observations = stream.observations(batch).to(device)
            targets = stream.labels(batch).to(device)
            logits = model(observations)
            loss_total += float(
                nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            )
            predictions.append(logits.argmax(dim=1).cpu())
            targets_all.append(targets.cpu())
    model.train(was_training)
    targets_cpu = torch.cat(targets_all)
    accuracy, balanced, macro_f1 = classification_metrics(
        torch.cat(predictions), targets_cpu, stream.classes
    )
    return Evaluation(loss_total / len(indices), accuracy, balanced, macro_f1, len(indices))


def evaluate_matrix(
    model: ExpandableBranchMLP,
    stream: ContinualStream,
    split: str,
    device: torch.device,
) -> list[float]:
    return [
        evaluate_task(model, stream, task, split, device).balanced_accuracy
        for task in stream.tasks
    ]


def _prune_transactionally(
    model: ExpandableBranchMLP,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    stream: ContinualStream,
    current_task: int,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, list[dict[str, Any]], list[dict[str, Any]]]:
    tolerance = float(config["pruning"]["maximum_task_damage"])
    minimum_age = int(config["pruning"]["minimum_branch_age_tasks"])
    events: list[dict[str, Any]] = []
    tombstones: list[dict[str, Any]] = []
    index = 0
    while index < len(model.branches):
        spec = model.branch_specs[index]
        age = current_task - spec.birth_task
        if age < minimum_age:
            index += 1
            continue
        baseline = [
            evaluate_task(model, stream, stream.tasks[task_id], "development", device)
            .balanced_accuracy
            for task_id in range(current_task + 1)
        ]
        model.disable_branch(index, True)
        ablated = [
            evaluate_task(model, stream, stream.tasks[task_id], "development", device)
            .balanced_accuracy
            for task_id in range(current_task + 1)
        ]
        model.disable_branch(index, False)
        damages = [before - after for before, after in zip(baseline, ablated, strict=True)]
        committed = max(damages, default=0.0) <= tolerance
        event: dict[str, Any] = {
            "task_id": current_task,
            "branch": spec.to_dict(),
            "age_tasks": age,
            "baseline": baseline,
            "ablated": ablated,
            "damages": damages,
            "maximum_damage": max(damages, default=0.0),
            "mean_damage": sum(damages) / len(damages),
            "tolerance": tolerance,
            "committed": committed,
        }
        if committed:
            removed_spec, state = model.remove_branch(index)
            tombstone = {
                "branch": removed_spec.to_dict(),
                "pruned_after_task": current_task,
                "state_sha256": tensor_state_sha256(state),
                "parameters": sum(tensor.numel() for tensor in state.values()),
            }
            tombstones.append(tombstone)
            optimizer = _rebuild_optimizer_preserving(model, optimizer, config)
            event["tombstone"] = tombstone
        else:
            index += 1
        events.append(event)
    return optimizer, events, tombstones


def _controller(config: dict[str, Any]) -> MemoryGrowthController:
    values = config["controller"]
    return MemoryGrowthController(
        warmup_steps=int(values["warmup_steps"]),
        cooldown_steps=int(values["cooldown_steps"]),
        persistence_windows=int(values["persistence_windows"]),
        plateau_window=int(values["plateau_window"]),
        plateau_relative_improvement=float(values["plateau_relative_improvement"]),
        target_metric=float(values["target_metric"]),
        pressure_threshold=float(values["pressure_threshold"]),
        branch_widths=tuple(int(item) for item in config["model"]["branch_widths"]),
    )


def _new_optimizer(
    model: ExpandableBranchMLP, config: dict[str, Any]
) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )


def _rebuild_optimizer_preserving(
    model: ExpandableBranchMLP,
    old: torch.optim.Optimizer,
    config: dict[str, Any],
) -> torch.optim.AdamW:
    new = _new_optimizer(model, config)
    for parameter in model.parameters():
        if parameter in old.state:
            new.state[parameter] = {
                key: value.clone() if isinstance(value, Tensor) else value
                for key, value in old.state[parameter].items()
            }
    return new


def _batch_balanced_accuracy(logits: Tensor, targets: Tensor, classes: int) -> float:
    _, balanced, _ = classification_metrics(
        logits.detach().argmax(dim=1).cpu(), targets.detach().cpu(), classes
    )
    return balanced


def _previous_task_retention_pressure(
    model: ExpandableBranchMLP,
    stream: ContinualStream,
    acquisition_matrix: list[list[float]],
    current_task: int,
    device: torch.device,
) -> float:
    if current_task == 0:
        return 0.0
    losses: list[float] = []
    for task_id in range(current_task):
        original = float(acquisition_matrix[task_id][task_id])
        retained = evaluate_task(
            model, stream, stream.tasks[task_id], "development", device
        ).balanced_accuracy
        losses.append(max(0.0, original - retained) / max(original, 1e-8))
    return sum(losses) / len(losses)


def _restore_for_verification(
    path: Path, device: torch.device
) -> tuple[ExpandableBranchMLP, dict[str, Any]]:
    from neurodev_phase36.io import load_checkpoint

    return load_checkpoint(path, device)


def _resolve(project_dir: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_dir / path).resolve()
