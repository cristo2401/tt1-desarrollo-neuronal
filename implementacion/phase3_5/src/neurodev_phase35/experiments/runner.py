"""Runner CIFAR-10 sin acceso al test y con controles de tamaño/cómputo pareados."""

from __future__ import annotations

import hashlib
import json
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
from neurodev_phase2.development.actions import OptimizerPolicy, StructuralAction
from neurodev_phase2.development.engine import StructuralEngine, StructuralSafetyKernel
from neurodev_phase2.development.events import JsonlStructuralEvents
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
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
from neurodev_phase35.data.cifar10 import (
    CIFAR10Partitions,
    class_counts,
    load_unsealed_partitions,
)
from neurodev_phase35.experiments.checkpoint import save_checkpoint
from neurodev_phase35.models.anatomy import (
    ArchitectureSpec,
    build_model,
    model_spec,
    training_macs,
)

CONDITIONS = (
    "ADAPTIVE",
    "STATIC_SMALL",
    "STATIC_FINAL",
    "STATIC_COMPUTE",
    "YOKED_COMPUTE",
)


@dataclass(frozen=True, slots=True)
class Evaluation:
    loss: float
    accuracy: float
    examples: int


class JsonlSink:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, payload: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, default=_json_default) + "\n")


class IndexBatchStream:
    def __init__(self, indices: Tensor, batch_size: int, seed: int) -> None:
        if indices.ndim != 1 or len(indices) < batch_size:
            raise ValueError("training indices must be one-dimensional and cover a full batch")
        self.indices = indices.clone()
        self.batch_size = batch_size
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.order = self.indices[torch.randperm(len(self.indices), generator=self.generator)]
        self.position = 0
        self.epoch = 0

    def next_indices(self) -> Tensor:
        if self.position + self.batch_size > len(self.order):
            self.order = self.indices[
                torch.randperm(len(self.indices), generator=self.generator)
            ]
            self.position = 0
            self.epoch += 1
        result = self.order[self.position : self.position + self.batch_size]
        self.position += self.batch_size
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "generator_state": self.generator.get_state(),
            "order": self.order,
            "position": self.position,
            "epoch": self.epoch,
        }


def load_config(path: Path, overrides: tuple[str, ...] = ()) -> dict[str, Any]:
    config = OmegaConf.load(path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    payload = OmegaConf.to_container(config, resolve=True, enum_to_str=True)
    if not isinstance(payload, dict):
        raise TypeError("Phase 3.5 config must resolve to a mapping")
    return cast(dict[str, Any], payload)


def validate_config(config: dict[str, Any]) -> None:
    if str(config.get("schema_version")) != "3.5.0":
        raise ValueError("Phase 3.5 requires schema 3.5.0")
    if config.get("suite") != "CIFAR10_CAPACITY":
        raise ValueError("Phase 3.5 primary suite must be CIFAR10_CAPACITY")
    if config.get("condition") not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if not bool(config["runtime"]["training_enabled"]):
        raise PermissionError("training requires runtime.training_enabled=true")
    widths = tuple(int(item) for item in config["model"]["width_ladder"])
    if tuple(sorted(set(widths))) != widths:
        raise ValueError("width ladder must be strictly increasing")
    if int(config["model"]["initial_width"]) != widths[0]:
        raise ValueError("initial width must be the first ladder value")
    diagnostic = int(config["training"]["diagnostic_interval"])
    report = int(config["training"]["report_interval"])
    if diagnostic <= 0 or report <= 0 or report % diagnostic:
        raise ValueError("report interval must be a positive multiple of diagnostic interval")
    if int(config["controller"]["cooldown_steps"]) % diagnostic:
        raise ValueError("controller cooldown must align with diagnostics")
    initial = ArchitectureSpec(
        int(config["model"]["input_features"]),
        widths[0],
        int(config["model"]["classes"]),
    )
    if initial.parameters >= int(config["model"]["hard_parameter_cap"]):
        raise ValueError("initial model must leave structural headroom")
    fractions = sum(
        float(config["data"][key])
        for key in ("train_fraction", "development_fraction", "validation_fraction")
    )
    if abs(fractions - 1.0) > 1e-9:
        raise ValueError("unsealed split fractions must sum to one")


def execute_experiment(
    config: dict[str, Any],
    project_dir: Path,
    *,
    control_plan_path: Path | None = None,
) -> Path:
    validate_config(config)
    condition = str(config["condition"])
    seed = int(config["runtime"]["seed"])
    device = torch.device(str(config["runtime"]["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    plan = PairedControlPlan.load(control_plan_path) if control_plan_path else None
    if condition in {"STATIC_FINAL", "STATIC_COMPUTE", "YOKED_UNIFORM"} and plan is None:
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

    data_root = _resolve(project_dir, str(config["data"]["data_root"]))
    manifest_path = _resolve(project_dir, str(config["data"]["split_manifest"]))
    partitions = load_unsealed_partitions(data_root, manifest_path)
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
    development_probe_indices = partitions.indices("development")[
        : int(config["data"]["diagnostic_probe_size"])
    ]
    development_probe_x = partitions.normalize(partitions.images[development_probe_indices]).to(
        device
    )
    development_probe_y = partitions.labels[development_probe_indices].to(device)
    schedule = {item.step: item for item in plan.yoked_schedule} if plan else {}
    manifest = {
        "schema_version": "3.5.0",
        "run_id": run_id,
        "experiment_id": config["experiment_id"],
        "config_hash": canonical_sha256(config),
        "suite": config["suite"],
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
        "protocol_sha256": _file_sha256(project_dir / "docs" / "PROTOCOL.md"),
        "gpu": _gpu_metadata(device),
        "split_manifest": str(manifest_path),
        "split_manifest_hash": partitions.manifest.manifest_hash,
        "split_counts": {
            split: class_counts(partitions.labels, partitions.indices(split))
            for split in ("train", "development", "validation")
        },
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
    checkpoint_interval = int(config["training"]["checkpoint_interval"])
    console_interval = int(config["training"]["console_interval"])
    loss_ema = 0.0
    accuracy_ema = 0.0
    ema_initialized = False
    growth_events: list[dict[str, Any]] = []
    report_trajectory: list[dict[str, Any]] = []
    training_macs_total = 0
    parameter_steps_total = 0
    nonfinite_events = 0
    rollbacks = 0
    resource_rejections = 0
    mutation_latency_ms: list[float] = []
    optimizer_steps = 0

    initial_development = _evaluate_split(
        cast(DynamicMLP, engine.state.model), partitions, "development", device, config
    )
    initial_validation = _evaluate_split(
        cast(DynamicMLP, engine.state.model), partitions, "validation", device, config
    )
    report_trajectory.append(
        _report_row(0, initial_development, initial_validation, initial_spec, 0, 0)
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    for step in range(1, total_steps + 1):
        model = cast(DynamicMLP, engine.state.model)
        optimizer = engine.state.optimizer
        spec_before_step = model_spec(model)
        batch_indices = stream.next_indices()
        observations = partitions.normalize(partitions.images[batch_indices]).to(
            device, non_blocking=True
        )
        targets = partitions.labels[batch_indices].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(observations)
        loss = nn.functional.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            nonfinite_events += 1
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()  # type: ignore[no-untyped-call]
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["optimizer"]["gradient_clip_norm"])
        )
        if not torch.isfinite(gradient_norm):
            nonfinite_events += 1
            raise FloatingPointError(f"non-finite gradient at step {step}")
        optimizer.step()
        optimizer_steps += 1
        engine.state.global_step = step
        raw_loss = float(loss.detach().item())
        raw_accuracy = float((logits.argmax(dim=1) == targets).float().mean().item())
        if not ema_initialized:
            loss_ema, accuracy_ema, ema_initialized = raw_loss, raw_accuracy, True
        else:
            loss_ema = 0.97 * loss_ema + 0.03 * raw_loss
            accuracy_ema = 0.97 * accuracy_ema + 0.03 * raw_accuracy
        training_macs_total += training_macs(spec_before_step, len(targets))
        parameter_steps_total += spec_before_step.parameters

        if condition == "YOKED_COMPUTE" and step in schedule:
            scheduled = schedule[step]
            decision_payload = {
                "action": scheduled.action,
                "reason_codes": ["YOKED_COMPUTE_MATCHED_SCHEDULE"],
                "target_spec": scheduled.target_spec.to_dict(),
            }
            outcome = _execute_growth(
                engine,
                scheduled.action,
                scheduled.target_spec,
                step,
                development_probe_x,
                development_probe_y,
                contract,
                run_id,
            )
            rollbacks += int(not outcome["committed"])
            resource_rejections += int(outcome["resource_rejected"])
            mutation_latency_ms.append(float(outcome["latency_ms"]))
            event = {"step": step, "source": "YOKED_COMPUTE", **decision_payload, **outcome}
            growth_events.append(event)
            events.write({"event": "GROWTH_OUTCOME", **event})

        if condition == "ADAPTIVE" and step % diagnostic_interval == 0:
            probe_eval = _evaluate_tensors(
                cast(DynamicMLP, engine.state.model), development_probe_x, development_probe_y
            )
            rank, rank_fraction = _representation_participation(
                cast(DynamicMLP, engine.state.model), development_probe_x
            )
            decision = controller.diagnose_and_decide(
                step=step,
                train_loss_ema=loss_ema,
                train_accuracy_ema=accuracy_ema,
                development_loss=probe_eval.loss,
                development_accuracy=probe_eval.accuracy,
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
                    development_probe_x,
                    development_probe_y,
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
                cast(DynamicMLP, engine.state.model), partitions, "development", device, config
            )
            validation = _evaluate_split(
                cast(DynamicMLP, engine.state.model), partitions, "validation", device, config
            )
            row = _report_row(
                step,
                development,
                validation,
                model_spec(cast(DynamicMLP, engine.state.model)),
                training_macs_total,
                parameter_steps_total,
            )
            report_trajectory.append(row)
            traces.write(row)

        if step % checkpoint_interval == 0 and step < total_steps:
            save_checkpoint(
                run_dir / "latest.pt",
                organism=engine.state,
                controller=controller,
                stream_state=stream.state_dict(),
                config=config,
                growth_events=growth_events,
                counters={
                    "training_macs_total": training_macs_total,
                    "parameter_steps_total": parameter_steps_total,
                    "loss_ema": loss_ema,
                    "accuracy_ema": accuracy_ema,
                },
            )

        if step % console_interval == 0:
            current = model_spec(cast(DynamicMLP, engine.state.model))
            print(
                f"[{condition} seed={seed}] step={step}/{total_steps} "
                f"loss={loss_ema:.4f} acc={accuracy_ema:.3f} "
                f"width={current.width} blocks={current.residual_blocks} "
                f"params={current.parameters:,}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - started
    final_model = cast(DynamicMLP, engine.state.model)
    final_spec = model_spec(final_model)
    final_development = _evaluate_split(final_model, partitions, "development", device, config)
    final_validation = _evaluate_split(final_model, partitions, "validation", device, config)
    vram = contract.snapshot(device)
    summary = {
        "schema_version": "3.5.0",
        "status": "COMPLETED",
        "run_id": run_id,
        "suite": config["suite"],
        "condition": condition,
        "seed": seed,
        "global_steps": total_steps,
        "optimizer_steps": optimizer_steps,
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
        "mean_training_macs_per_step": training_macs_total / total_steps,
        "development_loss": final_development.loss,
        "development_accuracy": final_development.accuracy,
        "validation_loss": final_validation.loss,
        "validation_accuracy": final_validation.accuracy,
        "best_validation_accuracy": max(
            float(item["validation_accuracy"]) for item in report_trajectory
        ),
        "best_validation_step": max(
            report_trajectory, key=lambda item: float(item["validation_accuracy"])
        )["step"],
        "validation_auc": _accuracy_auc(report_trajectory, "validation_accuracy", total_steps),
        "development_auc": _accuracy_auc(report_trajectory, "development_accuracy", total_steps),
        "growth_events": growth_events,
        "growth_credits": controller.growth_credits,
        "growth_count": sum(bool(item["committed"]) for item in growth_events),
        "first_growth_step": next(
            (int(item["step"]) for item in growth_events if item["committed"]), None
        ),
        "rollbacks": rollbacks,
        "resource_rejections": resource_rejections,
        "nonfinite_events": nonfinite_events,
        "mutation_latency_ms_mean": (
            sum(mutation_latency_ms) / len(mutation_latency_ms) if mutation_latency_ms else 0.0
        ),
        "vram": vram.to_dict(),
        "vram_peak_gib": vram.peak_allocated_bytes / 1024**3,
        "report_trajectory": report_trajectory,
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
            "accuracy_ema": accuracy_ema,
        },
    )
    latest = run_dir / "latest.pt"
    if latest.exists():
        latest.unlink()
    summary["checkpoint_restore_verified"] = _verify_checkpoint_restore(
        run_dir / "final.pt", final_model, development_probe_x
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


def _execute_growth(
    engine: StructuralEngine,
    action: str,
    target_spec: ArchitectureSpec,
    step: int,
    shadow_x: Tensor,
    shadow_y: Tensor,
    contract: VRAMContract,
    run_id: str,
) -> dict[str, Any]:
    current = model_spec(cast(DynamicMLP, engine.state.model))
    if target_spec.parameters <= current.parameters:
        raise ValueError("growth target must increase parameters")
    engine.state.optimizer.zero_grad(set_to_none=True)
    allowed, tier, estimated_peak = contract.mutation_preflight(
        next(engine.state.model.parameters()).device,
        engine.state.model,
        target_spec.parameters,
    )
    if not allowed:
        return {
            "committed": False,
            "resource_rejected": True,
            "rollback_reason": tier,
            "params_before": current.parameters,
            "params_after": current.parameters,
            "estimated_vram_peak_bytes": estimated_peak,
            "vram_tier": tier,
            "latency_ms": 0.0,
            "shadow_max_logit_delta": None,
        }
    mutation_id = f"p35-{run_id}-{step:06d}-{action.lower()}"
    if action == "WIDEN":
        proposal = MutationProposal(
            mutation_id,
            StructuralAction.WIDEN,
            "hidden",
            new_size=target_spec.width,
            optimizer_policy=OptimizerPolicy.ZERO_NEW_MOMENTS,
        )
    elif action == "ADD_BLOCK":
        proposal = MutationProposal(
            mutation_id,
            StructuralAction.ADD_BLOCK,
            "hidden",
            optimizer_policy=OptimizerPolicy.ZERO_NEW_MOMENTS,
        )
    else:
        raise ValueError(f"unsupported Phase 3.5 growth action {action}")
    started = time.perf_counter()
    result = engine.mutate(proposal, shadow_x, shadow_y)
    latency_ms = (time.perf_counter() - started) * 1000
    after = model_spec(cast(DynamicMLP, engine.state.model))
    if result.committed and after != target_spec:
        raise AssertionError(f"mutation reached {after}, expected {target_spec}")
    report = result.shadow_report
    return {
        "committed": result.committed,
        "resource_rejected": False,
        "rollback_reason": result.reason.value if result.reason else None,
        "params_before": result.params_before,
        "params_after": result.params_after,
        "estimated_vram_peak_bytes": estimated_peak,
        "vram_tier": tier,
        "latency_ms": latency_ms,
        "shadow_max_logit_delta": report.max_abs_logit_delta if report else None,
        "shadow_prediction_agreement": report.prediction_agreement if report else None,
        "optimizer_state_valid": report.optimizer_state_valid if report else None,
    }


def _evaluate_split(
    model: DynamicMLP,
    partitions: CIFAR10Partitions,
    split: str,
    device: torch.device,
    config: dict[str, Any],
) -> Evaluation:
    indices = partitions.indices(split)
    batch_size = int(config["data"]["evaluation_batch_size"])
    training = model.training
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.inference_mode():
        for offset in range(0, len(indices), batch_size):
            batch_indices = indices[offset : offset + batch_size]
            observations = partitions.normalize(partitions.images[batch_indices]).to(device)
            targets = partitions.labels[batch_indices].to(device)
            logits = model(observations)
            total_loss += float(
                nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            )
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += len(targets)
    model.train(training)
    return Evaluation(total_loss / total, total_correct / total, total)


def _evaluate_tensors(model: DynamicMLP, observations: Tensor, targets: Tensor) -> Evaluation:
    training = model.training
    model.eval()
    with torch.inference_mode():
        logits = model(observations)
        loss = float(nn.functional.cross_entropy(logits, targets).item())
        accuracy = float((logits.argmax(dim=1) == targets).float().mean().item())
    model.train(training)
    return Evaluation(loss, accuracy, len(targets))


def _representation_participation(model: DynamicMLP, observations: Tensor) -> tuple[float, float]:
    training = model.training
    model.eval()
    with torch.inference_mode():
        flattened = model.flatten(observations)
        hidden = model.activation(model.hidden(flattened)) * model.hidden_mask
        variance = hidden.float().var(dim=0, unbiased=False)
        effective = float((variance.sum().square() / (variance.square().sum() + 1e-12)).item())
    model.train(training)
    return effective, min(1.0, effective / max(1, model.hidden_width))


def _report_row(
    step: int,
    development: Evaluation,
    validation: Evaluation,
    spec: ArchitectureSpec,
    macs: int,
    parameter_steps: int,
) -> dict[str, Any]:
    return {
        "step": step,
        "development_loss": development.loss,
        "development_accuracy": development.accuracy,
        "validation_loss": validation.loss,
        "validation_accuracy": validation.accuracy,
        "architecture": spec.to_dict(),
        "training_macs_cumulative": macs,
        "parameter_steps_cumulative": parameter_steps,
    }


def _accuracy_auc(trajectory: list[dict[str, Any]], key: str, total_steps: int) -> float:
    area = 0.0
    for before, after in pairwise(trajectory):
        delta = int(after["step"]) - int(before["step"])
        area += delta * (float(before[key]) + float(after[key])) / 2
    return area / max(1, total_steps)


def _verify_checkpoint_restore(path: Path, model: DynamicMLP, probe: Tensor) -> bool:
    from neurodev_phase35.experiments.checkpoint import restore_model

    training = model.training
    model.eval()
    with torch.inference_mode():
        expected = model(probe).detach().cpu()
    restored, _ = restore_model(path, next(model.parameters()).device)
    restored.eval()
    with torch.inference_mode():
        actual = restored(probe).detach().cpu()
    model.train(training)
    return bool(torch.equal(expected, actual))


def _resolve(project_dir: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_dir / path).resolve()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _json_default(value: object) -> object:
    if isinstance(value, Tensor):
        if value.numel() == 1:
            return value.item()
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite value cannot be serialized")
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _source_tree_hash(project_dir: Path) -> str:
    workspace = project_dir.parent
    digest = hashlib.sha256()
    for phase in ("phase1", "phase2", "phase3", "phase3_5"):
        source = workspace / phase / "src"
        for path in sorted(source.rglob("*.py")):
            relative = path.relative_to(workspace).as_posix().encode("utf-8")
            digest.update(len(relative).to_bytes(4, "big"))
            digest.update(relative)
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gpu_metadata(device: torch.device) -> dict[str, Any] | None:
    if device.type != "cuda":
        return None
    properties = torch.cuda.get_device_properties(device)
    return {
        "name": properties.name,
        "total_memory_bytes": properties.total_memory,
        "compute_capability": [properties.major, properties.minor],
    }
