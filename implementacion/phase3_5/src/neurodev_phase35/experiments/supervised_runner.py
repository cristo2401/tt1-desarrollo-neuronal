"""Runner supervisado multidominio con el mismo motor estructural de Phase 3.5."""

from __future__ import annotations

import math
import os
import platform
import socket
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.core.ids import new_run_id
from neurodev.core.specs import SeedSpec
from neurodev.observability.hashing import canonical_sha256
from neurodev.training.reproducibility import configure_reproducibility
from neurodev_phase2.development.engine import StructuralEngine, StructuralSafetyKernel
from neurodev_phase2.development.events import JsonlStructuralEvents
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase3.resources.vram import VRAMContract
from omegaconf import OmegaConf
from torch import Tensor, nn

from neurodev_phase35.control.capacity_controller import (
    CapacityController,
    CapacityControllerConfig,
)
from neurodev_phase35.control.plans import PairedControlPlan
from neurodev_phase35.data.multidomain import PreparedPartitions
from neurodev_phase35.experiments.checkpoint import save_checkpoint
from neurodev_phase35.experiments.runner import (
    CONDITIONS,
    IndexBatchStream,
    JsonlSink,
    _execute_growth,
    _file_sha256,
    _gpu_metadata,
    _representation_participation,
    _source_tree_hash,
    _verify_checkpoint_restore,
    _write_json,
)
from neurodev_phase35.models.anatomy import (
    ArchitectureSpec,
    build_model,
    model_spec,
    training_macs,
)


@dataclass(frozen=True, slots=True)
class SupervisedEvaluation:
    loss: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    examples: int

    def primary(self, metric: str) -> float:
        if metric == "accuracy":
            return self.accuracy
        if metric == "balanced_accuracy":
            return self.balanced_accuracy
        raise ValueError(f"unknown primary metric {metric!r}")


def validate_multidomain_config(config: dict[str, Any], project_dir: Path) -> None:
    if str(config.get("schema_version")) != "3.5.1":
        raise ValueError("multidomain capacity suite requires schema 3.5.1")
    if config.get("suite") != "MULTIDOMAIN_CAPACITY":
        raise ValueError("suite must be MULTIDOMAIN_CAPACITY")
    if config.get("condition") not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if not bool(config["runtime"]["training_enabled"]):
        raise PermissionError("training requires runtime.training_enabled=true")
    manifest_path = _resolve(project_dir, str(config["data"]["manifest"]))
    partitions = PreparedPartitions.load(manifest_path)
    if int(config["model"]["input_features"]) != partitions.manifest.input_features:
        raise ValueError("model input differs from prepared manifest")
    if int(config["model"]["classes"]) != partitions.manifest.classes:
        raise ValueError("model classes differ from prepared manifest")
    widths = tuple(int(item) for item in config["model"]["width_ladder"])
    if tuple(sorted(set(widths))) != widths:
        raise ValueError("width ladder must be strictly increasing")
    if int(config["model"]["initial_width"]) != widths[0]:
        raise ValueError("initial width must start the width ladder")
    diagnostic = int(config["training"]["diagnostic_interval"])
    report = int(config["training"]["report_interval"])
    if min(diagnostic, report) <= 0 or report % diagnostic:
        raise ValueError("report interval must be a positive multiple of diagnostic interval")
    if int(config["controller"]["cooldown_steps"]) % diagnostic:
        raise ValueError("cooldown must align with diagnostic interval")


def execute_supervised_experiment(
    config: dict[str, Any],
    project_dir: Path,
    *,
    control_plan_path: Path | None = None,
) -> Path:
    validate_multidomain_config(config, project_dir)
    condition = str(config["condition"])
    seed = int(config["runtime"]["seed"])
    device = torch.device(str(config["runtime"]["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    plan = PairedControlPlan.load(control_plan_path) if control_plan_path else None
    if condition in {"STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE"} and plan is None:
        raise ValueError(f"{condition} requires a paired adaptive control plan")
    if plan is not None and plan.seed != seed:
        raise ValueError("control plan seed differs from run seed")

    configure_reproducibility(
        SeedSpec(seed, seed + 1, seed + 2, seed + 3, seed + 4),
        deterministic=bool(config["runtime"]["deterministic"]),
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    manifest_path = _resolve(project_dir, str(config["data"]["manifest"]))
    partitions = PreparedPartitions.load(manifest_path)
    primary_metric = partitions.manifest.primary_metric
    initial_spec = _condition_initial_spec(config, condition, plan)
    model = build_model(initial_spec).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["learning_rate"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
    )
    run_id = str(new_run_id())
    run_dir = _resolve(project_dir, str(config["logging"]["runs_dir"])) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "architectures").mkdir()
    (run_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(config), resolve=True), encoding="utf-8"
    )
    events = JsonlSink(run_dir / "events.jsonl")
    traces = JsonlSink(run_dir / "training_trace.jsonl")
    engine = StructuralEngine(
        OrganismState(model, optimizer, initial_snapshot(model, ("hidden",))),
        safety=StructuralSafetyKernel(
            hard_parameter_cap=int(config["model"]["hard_parameter_cap"]),
            float32_tolerance=float(config["model"]["shadow_absolute_tolerance"]),
            float32_relative_tolerance=float(config["model"]["shadow_relative_tolerance"]),
            max_loss_shock=float(config["model"]["shadow_max_loss_shock"]),
        ),
        events=JsonlStructuralEvents(run_dir / "structural_events.jsonl", run_id),
        history_dir=run_dir / "architectures",
    )
    controller = _build_controller(config)
    contract = VRAMContract(**cast(dict[str, Any], config["resources"]))
    stream = IndexBatchStream(
        partitions.indices("train"), int(config["training"]["batch_size"]), seed + 101
    )
    probe_indices = _balanced_probe_indices(
        partitions.labels,
        partitions.indices("development"),
        partitions.manifest.classes,
        int(config["data"]["diagnostic_probe_size"]),
    )
    probe_x = partitions.observations(probe_indices).to(device)
    probe_y = partitions.labels[probe_indices].to(device)
    class_weights = partitions.class_weights.to(device)
    schedule = {item.step: item for item in plan.yoked_schedule} if plan else {}
    manifest = {
        "schema_version": "3.5.1",
        "run_id": run_id,
        "experiment_id": config["experiment_id"],
        "config_hash": canonical_sha256(config),
        "suite": config["suite"],
        "scenario": partitions.manifest.scenario,
        "domain": partitions.manifest.domain,
        "condition": condition,
        "seed": seed,
        "device": str(device),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mamba_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "source_tree_sha256": _source_tree_hash(project_dir),
        "protocol_sha256": _file_sha256(project_dir / "docs" / "MULTIDOMAIN_PROTOCOL.md"),
        "gpu": _gpu_metadata(device),
        "data_manifest": str(manifest_path),
        "data_manifest_hash": partitions.manifest.manifest_hash,
        "primary_metric": primary_metric,
        "control_plan": str(control_plan_path.resolve()) if control_plan_path else None,
        "paired_adaptive_run_id": plan.adaptive_run_id if plan else None,
        "sealed_test_accessed": False,
        "architecture_initial": initial_spec.to_dict(),
        "vram_contract": contract.to_dict(),
    }
    _write_json(run_dir / "manifest.json", manifest)
    events.write({"event": "RUN_STARTED", **manifest})

    total_steps = int(config["training"]["steps"])
    batch_size = int(config["training"]["batch_size"])
    diagnostic_interval = int(config["training"]["diagnostic_interval"])
    report_interval = int(config["training"]["report_interval"])
    console_interval = int(config["training"]["console_interval"])
    loss_ema = 0.0
    metric_ema = 0.0
    ema_initialized = False
    growth_events: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    training_macs_total = 0
    parameter_steps_total = 0
    rollbacks = 0
    resource_rejections = 0
    mutation_latency_ms: list[float] = []

    development = _evaluate_split(model, partitions, "development", device, class_weights)
    validation = _evaluate_split(model, partitions, "validation", device, class_weights)
    trajectory.append(_report_row(0, development, validation, initial_spec, 0, 0, primary_metric))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    for step in range(1, total_steps + 1):
        current = cast(DynamicMLP, engine.state.model)
        current_optimizer = engine.state.optimizer
        spec_before = model_spec(current)
        batch_indices = stream.next_indices()
        observations = partitions.observations(batch_indices).to(device, non_blocking=True)
        targets = partitions.labels[batch_indices].to(device, non_blocking=True)
        current_optimizer.zero_grad(set_to_none=True)
        logits = current(observations)
        loss = nn.functional.cross_entropy(logits, targets, weight=class_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()  # type: ignore[no-untyped-call]
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            current.parameters(), float(config["optimizer"]["gradient_clip_norm"])
        )
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        current_optimizer.step()
        engine.state.global_step = step
        raw_loss = float(loss.detach().item())
        raw_metric = _balanced_accuracy_tensor(
            logits.argmax(dim=1), targets, partitions.manifest.classes
        )
        if not ema_initialized:
            loss_ema, metric_ema, ema_initialized = raw_loss, raw_metric, True
        else:
            loss_ema = 0.97 * loss_ema + 0.03 * raw_loss
            metric_ema = 0.97 * metric_ema + 0.03 * raw_metric
        training_macs_total += training_macs(spec_before, len(targets))
        parameter_steps_total += spec_before.parameters

        if condition == "YOKED_COMPUTE" and step in schedule:
            scheduled = schedule[step]
            outcome = _execute_growth(
                engine,
                scheduled.action,
                scheduled.target_spec,
                step,
                probe_x,
                probe_y,
                contract,
                run_id,
            )
            rollbacks += int(not outcome["committed"])
            resource_rejections += int(outcome["resource_rejected"])
            mutation_latency_ms.append(float(outcome["latency_ms"]))
            event = {
                "step": step,
                "source": "YOKED_COMPUTE",
                "action": scheduled.action,
                "reason_codes": ["YOKED_COMPUTE_MATCHED_SCHEDULE"],
                "target_spec": scheduled.target_spec.to_dict(),
                **outcome,
            }
            growth_events.append(event)
            events.write({"event": "GROWTH_OUTCOME", **event})

        if condition == "ADAPTIVE" and step % diagnostic_interval == 0:
            probe_eval = _evaluate_tensors(
                cast(DynamicMLP, engine.state.model),
                probe_x,
                probe_y,
                class_weights,
                partitions.manifest.classes,
            )
            rank, rank_fraction = _representation_participation(
                cast(DynamicMLP, engine.state.model), probe_x
            )
            decision = controller.diagnose_and_decide(
                step=step,
                train_loss_ema=loss_ema,
                train_accuracy_ema=metric_ema,
                development_loss=probe_eval.loss,
                development_accuracy=probe_eval.primary(primary_metric),
                representation_rank=rank,
                rank_fraction=rank_fraction,
                current_spec=model_spec(cast(DynamicMLP, engine.state.model)),
            )
            events.write({"event": "CAPACITY_DIAGNOSTIC", **decision.to_dict()})
            if decision.action != "NOOP" and decision.target_spec is not None:
                outcome = _execute_growth(
                    engine,
                    decision.action,
                    decision.target_spec,
                    step,
                    probe_x,
                    probe_y,
                    contract,
                    run_id,
                )
                rollbacks += int(not outcome["committed"])
                resource_rejections += int(outcome["resource_rejected"])
                mutation_latency_ms.append(float(outcome["latency_ms"]))
                if outcome["committed"]:
                    controller.record_growth(step, probe_eval.loss)
                else:
                    controller.record_rejection(step)
                event = {
                    "step": step,
                    "source": "ADAPTIVE_DIAGNOSTIC",
                    "action": decision.action,
                    "reason_codes": list(decision.reason_codes),
                    "diagnostic": decision.diagnostic.to_dict(),
                    "target_spec": decision.target_spec.to_dict(),
                    **outcome,
                }
                growth_events.append(event)
                events.write({"event": "GROWTH_OUTCOME", **event})

        if step % report_interval == 0 or step == total_steps:
            development = _evaluate_split(
                cast(DynamicMLP, engine.state.model),
                partitions,
                "development",
                device,
                class_weights,
            )
            validation = _evaluate_split(
                cast(DynamicMLP, engine.state.model),
                partitions,
                "validation",
                device,
                class_weights,
            )
            row = _report_row(
                step,
                development,
                validation,
                model_spec(cast(DynamicMLP, engine.state.model)),
                training_macs_total,
                parameter_steps_total,
                primary_metric,
            )
            trajectory.append(row)
            traces.write(row)
        if step % console_interval == 0:
            spec = model_spec(cast(DynamicMLP, engine.state.model))
            print(
                f"[{partitions.manifest.scenario}/{condition} seed={seed}] "
                f"step={step}/{total_steps} metric={metric_ema:.3f} "
                f"width={spec.width} blocks={spec.residual_blocks} params={spec.parameters:,}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - started
    final_model = cast(DynamicMLP, engine.state.model)
    final_spec = model_spec(final_model)
    development = _evaluate_split(final_model, partitions, "development", device, class_weights)
    validation = _evaluate_split(final_model, partitions, "validation", device, class_weights)
    vram = contract.snapshot(device)
    summary = {
        "schema_version": "3.5.1",
        "status": "COMPLETED",
        "run_id": run_id,
        "suite": config["suite"],
        "scenario": partitions.manifest.scenario,
        "domain": partitions.manifest.domain,
        "condition": condition,
        "seed": seed,
        "global_steps": total_steps,
        "optimizer_steps": total_steps,
        "batch_size": batch_size,
        "wall_seconds": wall_seconds,
        "gpu_seconds": wall_seconds if device.type == "cuda" else 0.0,
        "architecture_initial": initial_spec.to_dict(),
        "architecture_final": final_spec.to_dict(),
        "parameters_initial": initial_spec.parameters,
        "parameters_final": final_spec.parameters,
        "parameters_peak": max(
            [initial_spec.parameters]
            + [int(item["target_spec"]["parameters"]) for item in growth_events]
        ),
        "parameter_steps_total": parameter_steps_total,
        "mean_parameters_per_step": parameter_steps_total / total_steps,
        "training_macs_total": training_macs_total,
        "primary_metric": primary_metric,
        "development_metric": development.primary(primary_metric),
        "validation_metric": validation.primary(primary_metric),
        "validation_accuracy": validation.accuracy,
        "validation_balanced_accuracy": validation.balanced_accuracy,
        "validation_macro_f1": validation.macro_f1,
        "best_validation_metric": max(float(item["validation_metric"]) for item in trajectory),
        "validation_auc": _metric_auc(trajectory, total_steps),
        "growth_events": growth_events,
        "growth_credits": controller.growth_credits,
        "growth_count": sum(bool(item["committed"]) for item in growth_events),
        "first_growth_step": next(
            (int(item["step"]) for item in growth_events if item["committed"]), None
        ),
        "rollbacks": rollbacks,
        "resource_rejections": resource_rejections,
        "nonfinite_events": 0,
        "mutation_latency_ms_mean": (
            sum(mutation_latency_ms) / len(mutation_latency_ms) if mutation_latency_ms else 0.0
        ),
        "vram": vram.to_dict(),
        "vram_peak_gib": vram.peak_allocated_bytes / 1024**3,
        "report_trajectory": trajectory,
        "sealed_test_accessed": False,
        "checkpoint_restore_verified": False,
    }
    save_checkpoint(
        run_dir / "final.pt",
        organism=engine.state,
        controller=controller,
        stream_state=stream.state_dict(),
        config=config,
        growth_events=growth_events,
        counters={
            "training_macs_total": training_macs_total,
            "parameter_steps_total": parameter_steps_total,
            "loss_ema": loss_ema,
            "metric_ema": metric_ema,
        },
    )
    summary["checkpoint_restore_verified"] = _verify_checkpoint_restore(
        run_dir / "final.pt", final_model, probe_x
    )
    _write_json(run_dir / "summary.json", summary)
    events.write({"event": "RUN_COMPLETED", **summary})
    return run_dir


def _condition_initial_spec(
    config: dict[str, Any], condition: str, plan: PairedControlPlan | None
) -> ArchitectureSpec:
    base = ArchitectureSpec(
        int(config["model"]["input_features"]),
        int(config["model"]["initial_width"]),
        int(config["model"]["classes"]),
    )
    if condition == "STATIC_FINAL":
        assert plan is not None
        return plan.final_spec
    if condition == "STATIC_COMPUTE":
        assert plan is not None
        return plan.compute_matched_spec
    return base


def _build_controller(config: dict[str, Any]) -> CapacityController:
    values = config["controller"]
    return CapacityController(
        CapacityControllerConfig(
            warmup_steps=int(values["warmup_steps"]),
            cooldown_steps=int(values["cooldown_steps"]),
            persistence_windows=int(values["persistence_windows"]),
            plateau_window=int(values["plateau_window"]),
            plateau_relative_improvement=float(values["plateau_relative_improvement"]),
            underfit_target_accuracy=float(values["underfit_target_accuracy"]),
            maximum_generalization_gap=float(values["maximum_generalization_gap"]),
            minimum_rank_fraction=float(values["minimum_rank_fraction"]),
            growth_pressure_threshold=float(values["growth_pressure_threshold"]),
            minimum_post_growth_relative_gain=float(
                values["minimum_post_growth_relative_gain"]
            ),
            width_ladder=tuple(int(item) for item in config["model"]["width_ladder"]),
            maximum_residual_blocks=int(config["model"]["maximum_residual_blocks"]),
            hard_parameter_cap=int(config["model"]["hard_parameter_cap"]),
        )
    )


def _evaluate_split(
    model: DynamicMLP,
    partitions: PreparedPartitions,
    split: str,
    device: torch.device,
    class_weights: Tensor,
) -> SupervisedEvaluation:
    indices = partitions.indices(split)
    batch_size = 1024
    outputs: list[Tensor] = []
    targets_cpu: list[Tensor] = []
    total_loss = 0.0
    training = model.training
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(indices), batch_size):
            batch_indices = indices[offset : offset + batch_size]
            observations = partitions.observations(batch_indices).to(device)
            targets = partitions.labels[batch_indices].to(device)
            logits = model(observations)
            total_loss += float(
                nn.functional.cross_entropy(
                    logits, targets, weight=class_weights, reduction="sum"
                ).item()
            )
            outputs.append(logits.argmax(dim=1).cpu())
            targets_cpu.append(targets.cpu())
    model.train(training)
    predictions = torch.cat(outputs)
    targets = torch.cat(targets_cpu)
    accuracy, balanced, macro_f1 = _classification_metrics(
        predictions, targets, partitions.manifest.classes
    )
    return SupervisedEvaluation(
        total_loss / len(targets), accuracy, balanced, macro_f1, len(targets)
    )


def _evaluate_tensors(
    model: DynamicMLP,
    observations: Tensor,
    targets: Tensor,
    class_weights: Tensor,
    classes: int,
) -> SupervisedEvaluation:
    training = model.training
    model.eval()
    with torch.inference_mode():
        logits = model(observations)
        loss = float(nn.functional.cross_entropy(logits, targets, weight=class_weights).item())
        predictions = logits.argmax(dim=1)
    model.train(training)
    accuracy, balanced, macro_f1 = _classification_metrics(
        predictions.cpu(), targets.cpu(), classes
    )
    return SupervisedEvaluation(loss, accuracy, balanced, macro_f1, len(targets))


def _classification_metrics(
    predictions: Tensor, targets: Tensor, classes: int
) -> tuple[float, float, float]:
    encoded = targets * classes + predictions
    confusion = torch.bincount(encoded, minlength=classes * classes).reshape(classes, classes)
    true_positive = confusion.diag().to(torch.float64)
    support = confusion.sum(dim=1).to(torch.float64)
    predicted = confusion.sum(dim=0).to(torch.float64)
    recall = true_positive / support.clamp_min(1)
    precision = true_positive / predicted.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    accuracy = float(true_positive.sum().item() / max(1, int(confusion.sum().item())))
    present = support > 0
    return accuracy, float(recall[present].mean().item()), float(f1[present].mean().item())


def _balanced_accuracy_tensor(predictions: Tensor, targets: Tensor, classes: int) -> float:
    _, balanced, _ = _classification_metrics(predictions.detach().cpu(), targets.cpu(), classes)
    return balanced


def _balanced_probe_indices(
    labels: Tensor, indices: Tensor, classes: int, requested: int
) -> Tensor:
    selected: list[Tensor] = []
    per_class = max(1, requested // classes)
    for label in range(classes):
        candidates = indices[labels[indices] == label]
        selected.append(candidates[:per_class])
    result = torch.cat(selected)
    if len(result) < requested:
        mask = ~torch.isin(indices, result)
        result = torch.cat((result, indices[mask][: requested - len(result)]))
    return result[:requested]


def _report_row(
    step: int,
    development: SupervisedEvaluation,
    validation: SupervisedEvaluation,
    spec: ArchitectureSpec,
    macs: int,
    parameter_steps: int,
    primary_metric: str,
) -> dict[str, Any]:
    return {
        "step": step,
        "development_loss": development.loss,
        "development_metric": development.primary(primary_metric),
        "development_accuracy": development.accuracy,
        "development_balanced_accuracy": development.balanced_accuracy,
        "validation_loss": validation.loss,
        "validation_metric": validation.primary(primary_metric),
        "validation_accuracy": validation.accuracy,
        "validation_balanced_accuracy": validation.balanced_accuracy,
        "validation_macro_f1": validation.macro_f1,
        "architecture": spec.to_dict(),
        "training_macs_cumulative": macs,
        "parameter_steps_cumulative": parameter_steps,
    }


def _metric_auc(trajectory: list[dict[str, Any]], total_steps: int) -> float:
    area = 0.0
    for before, after in pairwise(trajectory):
        delta = int(after["step"]) - int(before["step"])
        area += delta * (
            float(before["validation_metric"]) + float(after["validation_metric"])
        ) / 2
    return area / max(1, total_steps)


def _resolve(project_dir: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_dir / path).resolve()


def ensure_finite_summary(summary: dict[str, Any]) -> None:
    for value in summary.values():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("summary contains a non-finite value")
