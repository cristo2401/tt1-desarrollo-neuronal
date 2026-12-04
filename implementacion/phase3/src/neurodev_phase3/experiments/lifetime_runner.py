"""Runner reproducible de vidas continuas con desarrollo y aprendizaje adaptativos."""

from __future__ import annotations

import json
import math
import os
import platform
import socket
import time
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.core.ids import new_run_id
from neurodev.core.specs import SeedSpec
from neurodev.observability.hashing import canonical_sha256
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from neurodev.training.reproducibility import configure_reproducibility
from neurodev_phase2.development.actions import (
    OptimizerPolicy,
    PruneKind,
    StructuralAction,
)
from neurodev_phase2.development.engine import StructuralEngine, StructuralSafetyKernel
from neurodev_phase2.development.events import JsonlStructuralEvents
from neurodev_phase2.development.identity import (
    ArchitectureSnapshot,
    ModuleIdentity,
    ParameterIdentity,
    UnitIdentity,
    initial_snapshot,
)
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock
from neurodev_phase2.morphisms.base import WidenRecord
from neurodev_phase2.morphisms.compaction import parameter_count
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from neurodev_phase3.benchmarks.synthetic_capacity import SyntheticTask, generate_task
from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.controllers.development_heuristic import (
    HeuristicControllerConfig,
    HeuristicDevelopmentController,
)
from neurodev_phase3.experiments.diagnostic_builder import build_diagnostic_snapshot
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.homeostasis.safety_kernel import IndividualSafetyKernel
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.memory.replay_sampler import compose_replay_batch
from neurodev_phase3.metrics.homeostasis import oscillation_rate, structural_volatility
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState
from neurodev_phase3.organism.lifetime import LifetimeOrchestrator, LifetimeState
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator, RegulatorConfig
from neurodev_phase3.regulation.controls import LearningControls
from neurodev_phase3.regulation.sample_weighting import (
    apply_lr_multiplier,
    normalized_sample_weights,
)
from neurodev_phase3.resources.vram import VRAMContract


@dataclass(frozen=True, slots=True)
class TaskData:
    task_id: str
    train_x: Tensor
    train_y: Tensor
    validation_x: Tensor
    validation_y: Tensor
    sealed_x: Tensor | None = None
    sealed_y: Tensor | None = None


@dataclass(slots=True)
class TrainingTrace:
    global_step: int
    task_id: str
    task_step: int
    train_loss: float
    validation_loss: float | None
    validation_accuracy: float | None
    parameters: int
    hidden_width: int
    residual_blocks: int
    lr_multiplier: float
    replay_ratio: float
    vram_allocated_bytes: int
    vram_reserved_bytes: int
    wall_seconds: float


class JsonlSink:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, payload: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, default=_json_default) + "\n")


class TensorBatchStream:
    def __init__(self, x: Tensor, y: Tensor, batch_size: int, seed: int) -> None:
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(len(y), generator=self.generator)
        self.position = 0

    def next(self) -> tuple[Tensor, Tensor]:
        if self.position + self.batch_size > len(self.order):
            self.order = torch.randperm(len(self.y), generator=self.generator)
            self.position = 0
        indices = self.order[self.position : self.position + self.batch_size]
        self.position += self.batch_size
        return self.x[indices], self.y[indices]


def load_lifetime_config(path: Path, overrides: tuple[str, ...] = ()) -> dict[str, Any]:
    config = OmegaConf.load(path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    payload = OmegaConf.to_container(config, resolve=True, enum_to_str=True)
    if not isinstance(payload, dict):
        raise TypeError("Phase 3 training config must resolve to a mapping")
    return cast(dict[str, Any], payload)


def validate_lifetime_config(config: dict[str, Any]) -> None:
    if not bool(config["runtime"]["training_enabled"]):
        raise PermissionError("Phase 3 training requires runtime.training_enabled=true")
    if config["suite"] not in {"SYNTHETIC_CAPACITY", "FMNIST_SPLIT_5X2"}:
        raise ValueError("unknown Phase 3 lifetime suite")
    if config["condition"] not in {
        "DEV0_LEARN0",
        "DEV0_LEARN1",
        "DEV1_LEARN0",
        "DEV1_LEARN1",
    }:
        raise ValueError("condition must belong to the frozen 2x2 factorial")
    diagnostic_interval = int(config["training"]["diagnostic_interval"])
    development_interval = int(config["training"]["development_interval"])
    if development_interval % diagnostic_interval:
        raise ValueError("development_interval must be divisible by diagnostic_interval")
    if not 50 <= diagnostic_interval <= 250:
        raise ValueError("diagnostic interval is outside the frozen Phase 3 range")
    if not 250 <= development_interval <= 1000:
        raise ValueError("development interval is outside the frozen Phase 3 range")


def execute_lifetime(config: dict[str, Any], project_dir: Path) -> Path:
    validate_lifetime_config(config)
    seed = int(config["runtime"]["seed"])
    device = torch.device(str(config["runtime"]["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seeds = SeedSpec(seed, seed + 1, seed + 2, seed + 3, seed + 4)
    configure_reproducibility(
        seeds, deterministic=bool(config["runtime"].get("deterministic", True))
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    run_id = str(new_run_id())
    run_dir = _resolve(project_dir, str(config["logging"]["runs_dir"])) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    (run_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(config), resolve=True), encoding="utf-8"
    )
    event_sink = JsonlSink(run_dir / "vital_events.jsonl")
    trace_sink = JsonlSink(run_dir / "training_trace.jsonl")
    tasks, data_evidence = _load_tasks(config, project_dir, seed)
    model_config = cast(dict[str, Any], config["model"])
    model = DynamicMLP(
        int(model_config["input_features"]),
        int(model_config["initial_width"]),
        int(model_config["classes"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["learning_rate"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
    )
    hard_cap = int(config["homeostasis"]["hard_parameter_cap"])
    engine = StructuralEngine(
        OrganismState(model, optimizer, initial_snapshot(model, ("hidden",))),
        safety=StructuralSafetyKernel(
            hard_parameter_cap=hard_cap,
            float32_tolerance=float(config["homeostasis"]["shadow_float32_tolerance"]),
            float32_relative_tolerance=float(
                config["homeostasis"]["shadow_float32_relative_tolerance"]
            ),
            max_loss_shock=float(config["homeostasis"]["max_loss_shock"]),
        ),
        events=JsonlStructuralEvents(run_dir / "structural_events.jsonl", run_id),
        history_dir=run_dir / "architectures",
    )
    lifetime = _build_lifetime(config, model, seed)
    orchestrator = LifetimeOrchestrator(lifetime)
    contract = VRAMContract(**cast(dict[str, Any], config["vram_contract"]))
    adaptive_development = str(config["condition"]).startswith("DEV1")
    adaptive_learning = str(config["condition"]).endswith("LEARN1")
    manifest = {
        "run_id": run_id,
        "schema_version": "3.0.0",
        "config_hash": canonical_sha256(config),
        "suite": config["suite"],
        "condition": config["condition"],
        "seed": seed,
        "device": str(device),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "data": data_evidence,
        "vram_contract": contract.to_dict(),
        "sealed_test_accessed_during_training": False,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    event_sink.write({"event": "LIFETIME_STARTED", **manifest})

    train_started = time.perf_counter()
    train_loss_ema = 0.0
    loss_initialized = False
    loss_history: list[float] = []
    best_accuracy: dict[str, float] = {}
    final_task_metrics: list[dict[str, Any]] = []
    gradient_ratios: dict[str, float] = {}
    recent_actions: list[str] = []
    executed_actions: list[tuple[str, str, int]] = []
    parameter_trajectory = [parameter_count(model)]
    mutation_latencies_ms: list[float] = []
    rollback_count = 0
    mutation_proposals = 0
    nonfinite_events = 0
    resource_rejections = 0
    diagnostic_interval = int(config["training"]["diagnostic_interval"])
    development_interval = int(config["training"]["development_interval"])
    base_lr = float(config["optimizer"]["learning_rate"])
    controls = LearningControls()
    diagnostic_records = 0
    for task_index, task in enumerate(tasks):
        stream = TensorBatchStream(
            task.train_x,
            task.train_y,
            int(config["training"]["batch_size"]),
            seed + task_index * 1009,
        )
        event_sink.write(
            {
                "event": "TASK_STARTED",
                "task_id": task.task_id,
                "task_index": task_index,
                "global_step": engine.state.global_step,
            }
        )
        steps_per_task = int(config["training"]["steps_per_task"])
        for task_step in range(1, steps_per_task + 1):
            batch_started = time.perf_counter()
            current_x_cpu, current_y_cpu = stream.next()
            if (
                task_step % int(config["training"]["replay_add_interval"]) == 0
                and len(current_y_cpu) > 0
            ):
                add_count = min(
                    int(config["training"]["replay_add_per_interval"]),
                    len(current_y_cpu),
                )
                lifetime.replay.add_batch(
                    current_x_cpu[:add_count], current_y_cpu[:add_count], task_id=task.task_id
                )
            observations = current_x_cpu.to(device, non_blocking=True)
            targets = current_y_cpu.to(device, non_blocking=True)
            if adaptive_learning:
                observations, targets, _ = compose_replay_batch(
                    observations, targets, lifetime.replay, controls.replay_ratio
                )
            optimizer = engine.state.optimizer
            model = cast(DynamicMLP, engine.state.model)
            optimizer.zero_grad(set_to_none=True)
            logits = model(observations)
            losses = nn.functional.cross_entropy(logits, targets, reduction="none")
            sample_weights = (
                normalized_sample_weights(targets, controls.group_weights)
                if adaptive_learning
                else torch.ones_like(losses)
            )
            loss = (losses * sample_weights).mean()
            if not torch.isfinite(loss):
                nonfinite_events += 1
                raise FloatingPointError("non-finite training loss")
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["optimizer"]["gradient_clip_norm"])
            )
            gradient_ratios = _gradient_ratios(model, lifetime.lifecycle)
            apply_lr_multiplier(
                optimizer.param_groups,
                tuple(base_lr for _ in optimizer.param_groups),
                controls.lr_multiplier if adaptive_learning else 1.0,
            )
            optimizer.step()
            engine.state.global_step += 1
            lifetime.global_step = engine.state.global_step
            raw_loss = float(loss.detach().item())
            train_loss_ema = (
                raw_loss if not loss_initialized else 0.97 * train_loss_ema + 0.03 * raw_loss
            )
            loss_initialized = True

            validation_loss: float | None = None
            validation_accuracy: float | None = None
            if engine.state.global_step % diagnostic_interval == 0:
                diagnostic_records += 1
                probe_x = task.validation_x[: int(config["training"]["probe_size"])].to(device)
                probe_y = task.validation_y[: int(config["training"]["probe_size"])].to(device)
                validation_loss, validation_accuracy = _evaluate(model, probe_x, probe_y)
                seen_probe_scores = _evaluate_seen_probes(
                    model,
                    tasks[: task_index + 1],
                    device,
                    int(config["training"]["probe_size"]),
                )
                interference, forgetting = _continual_pressure(seen_probe_scores, best_accuracy)
                novelty = _novelty_signal(
                    config,
                    tasks,
                    task_index,
                    task_step,
                    validation_loss,
                    loss_history,
                )
                estimated_after = _largest_candidate_parameter_count(model, hard_cap)
                snapshot = build_diagnostic_snapshot(
                    model,
                    lifetime.lifecycle,
                    probe_x,
                    probe_y,
                    global_step=engine.state.global_step,
                    task_id=task.task_id,
                    train_loss=train_loss_ema,
                    validation_loss=validation_loss,
                    loss_history=tuple(loss_history),
                    novelty=novelty,
                    interference=interference,
                    forgetting=forgetting,
                    hard_parameter_cap=hard_cap,
                    recent_actions=tuple(recent_actions[-4:]),
                    gradient_ratios=gradient_ratios,
                )
                last_structural_step = lifetime.homeostasis.state.last_structural_step
                action_window_open = engine.state.global_step >= development_interval and (
                    last_structural_step is None
                    or engine.state.global_step - last_structural_step >= development_interval
                )
                decision, adaptive_controls = orchestrator.diagnostic_cycle(
                    snapshot,
                    current_width=model.hidden_width,
                    estimated_parameters_after=estimated_after,
                    allow_structural_action=adaptive_development and action_window_open,
                )
                controls = adaptive_controls if adaptive_learning else LearningControls()
                loss_history.append(validation_loss)
                event_sink.write(
                    {
                        "event": "DIAGNOSTIC",
                        "global_step": engine.state.global_step,
                        "task_id": task.task_id,
                        "signals": snapshot.to_dict(),
                        "decision": decision.to_dict(),
                        "controls": controls.to_dict(),
                    }
                )
                if decision.selected_action is not DevelopmentAction.NOOP:
                    mutation_proposals += int(
                        decision.selected_action
                        in {
                            DevelopmentAction.WIDEN,
                            DevelopmentAction.ADD_BLOCK,
                            DevelopmentAction.PRUNE_COMPACT,
                        }
                    )
                    action_started = time.perf_counter()
                    outcome = _execute_decision(
                        engine,
                        orchestrator,
                        decision,
                        probe_x,
                        probe_y,
                        contract,
                        event_sink,
                    )
                    latency_ms = (time.perf_counter() - action_started) * 1000
                    mutation_latencies_ms.append(latency_ms)
                    if outcome["executed"]:
                        action_name = decision.selected_action.value
                        recent_actions.append(action_name)
                        target = str(outcome.get("module_id") or decision.target_module_id or "")
                        executed_actions.append((action_name, target, engine.state.global_step))
                        parameter_trajectory.append(parameter_count(engine.state.model))
                    rollback_count += int(outcome["rolled_back"])
                    resource_rejections += int(outcome["resource_rejected"])
                    event_sink.write(
                        {
                            "event": "DEVELOPMENT_OUTCOME",
                            "global_step": engine.state.global_step,
                            "task_id": task.task_id,
                            "decision": decision.to_dict(),
                            "latency_ms": latency_ms,
                            **outcome,
                        }
                    )

            if task_step % int(config["logging"]["trace_interval"]) == 0:
                vram = contract.snapshot(device)
                trace_sink.write(
                    asdict(
                        TrainingTrace(
                            global_step=engine.state.global_step,
                            task_id=task.task_id,
                            task_step=task_step,
                            train_loss=train_loss_ema,
                            validation_loss=validation_loss,
                            validation_accuracy=validation_accuracy,
                            parameters=parameter_count(engine.state.model),
                            hidden_width=cast(DynamicMLP, engine.state.model).hidden_width,
                            residual_blocks=len(cast(DynamicMLP, engine.state.model).blocks),
                            lr_multiplier=controls.lr_multiplier,
                            replay_ratio=controls.replay_ratio,
                            vram_allocated_bytes=vram.allocated_bytes,
                            vram_reserved_bytes=vram.reserved_bytes,
                            wall_seconds=time.perf_counter() - batch_started,
                        )
                    )
                )

        task_metrics = _task_end_metrics(
            cast(DynamicMLP, engine.state.model), tasks[: task_index + 1], device
        )
        for item in task_metrics:
            best_accuracy[item["task_id"]] = max(
                best_accuracy.get(item["task_id"], 0.0), float(item["accuracy"])
            )
        task_summary = {
            "task_id": task.task_id,
            "global_step": engine.state.global_step,
            "seen_tasks": task_metrics,
            "average_accuracy": sum(float(item["accuracy"]) for item in task_metrics)
            / len(task_metrics),
            "parameters": parameter_count(engine.state.model),
        }
        final_task_metrics.append(task_summary)
        event_sink.write({"event": "TASK_COMPLETED", **task_summary})
        _save_training_checkpoint(
            run_dir / "checkpoints" / f"task_{task_index + 1:02d}.pt",
            engine,
            lifetime,
            task_index,
            task.task_id,
            config,
        )

    model = cast(DynamicMLP, engine.state.model)
    sealed_results = (
        _sealed_evaluation(model, _load_sealed_tasks(config, project_dir), device)
        if config["suite"] == "FMNIST_SPLIT_5X2"
        else []
    )
    vram_final = contract.snapshot(device)
    duration = time.perf_counter() - train_started
    action_counts: dict[str, int] = {}
    for action, _, _ in executed_actions:
        action_counts[action] = action_counts.get(action, 0) + 1
    final_seen = final_task_metrics[-1]["seen_tasks"]
    final_average_accuracy = sum(float(item["accuracy"]) for item in final_seen) / len(final_seen)
    summary = {
        "run_id": run_id,
        "status": "COMPLETED",
        "suite": config["suite"],
        "condition": config["condition"],
        "seed": seed,
        "global_steps": engine.state.global_step,
        "wall_seconds": duration,
        "final_average_validation_accuracy": final_average_accuracy,
        "final_task_metrics": final_task_metrics,
        "sealed_test": sealed_results,
        "sealed_test_accessed_after_training": bool(sealed_results),
        "parameters_initial": parameter_trajectory[0],
        "parameters_final": parameter_count(model),
        "parameters_peak": max(parameter_trajectory),
        "hidden_width_final": model.hidden_width,
        "residual_blocks_final": len(model.blocks),
        "lifecycle_counts": _lifecycle_counts(lifetime.lifecycle),
        "action_counts": action_counts,
        "executed_actions": executed_actions,
        "mutation_proposals": mutation_proposals,
        "rollbacks": rollback_count,
        "resource_rejections": resource_rejections,
        "nonfinite_events": nonfinite_events,
        "diagnostic_records": diagnostic_records,
        "oscillation_rate": oscillation_rate(
            tuple(executed_actions), int(config["homeostasis"]["structural_cooldown"])
        ),
        "structural_volatility": structural_volatility(
            tuple(
                abs(after - before) / max(1, before)
                for before, after in pairwise(parameter_trajectory)
            ),
            max(1, engine.state.global_step),
        ),
        "mutation_latency_ms_mean": (
            sum(mutation_latencies_ms) / len(mutation_latencies_ms)
            if mutation_latencies_ms
            else 0.0
        ),
        "vram": vram_final.to_dict(),
        "vram_peak_gib": vram_final.peak_allocated_bytes / 1024**3,
        "parameter_trajectory": parameter_trajectory,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    event_sink.write({"event": "LIFETIME_COMPLETED", **summary})
    return run_dir


def _build_lifetime(config: dict[str, Any], model: DynamicMLP, seed: int) -> LifetimeState:
    homeostatic = cast(dict[str, Any], config["homeostasis"])
    constraints = HomeostasisConstraints(
        minimum_maturity_age=int(homeostatic["minimum_maturity_age"]),
        minimum_diagnostic_windows=int(homeostatic["minimum_diagnostic_windows"]),
        structural_cooldown=int(homeostatic["structural_cooldown"]),
        rollback_cooldown_multiplier=int(homeostatic["rollback_cooldown_multiplier"]),
        persistence_windows=int(homeostatic["persistence_windows"]),
        grow_on_threshold=float(homeostatic["grow_on_threshold"]),
        grow_off_threshold=float(homeostatic["grow_off_threshold"]),
        prune_threshold=float(homeostatic["prune_threshold"]),
        maximum_width_fraction=float(homeostatic["maximum_width_fraction"]),
        maximum_actions_per_task=int(homeostatic["maximum_actions_per_task"]),
        dormant_observation_steps=int(homeostatic["dormant_observation_steps"]),
        budget_target_fraction=float(homeostatic["budget_target_fraction"]),
        hard_parameter_cap=int(homeostatic["hard_parameter_cap"]),
    )
    controller = HeuristicDevelopmentController(
        HeuristicControllerConfig(
            growth_threshold=float(homeostatic["growth_threshold"]),
            prune_threshold=float(homeostatic["controller_prune_threshold"]),
            reactivation_importance=float(homeostatic["reactivation_importance"]),
            dormant_safe_importance=float(homeostatic["dormant_safe_importance"]),
            default_widen_units=int(homeostatic["default_widen_units"]),
            widen_before_add_block=int(homeostatic["widen_before_add_block"]),
        )
    )
    regulator = AdaptiveRuleRegulator(RegulatorConfig())
    registry = LifecycleRegistry()
    registry.birth(
        module_id="base-hidden",
        module_type="ProtectedBaseCohort",
        parent_module_ids=(),
        birth_mutation_id="INITIAL_ARCHITECTURE",
        birth_step=0,
        unit_ids=tuple(f"hidden.unit.initial.{index:04d}" for index in range(model.hidden_width)),
        parameter_ids=("hidden.weight", "hidden.bias", "output.weight"),
        protected=True,
        runtime_path="hidden",
        cohort_indices=tuple(range(model.hidden_width)),
        reason_codes=("PROTECTED_BASE",),
    )
    return LifetimeState(
        lifecycle=registry,
        homeostasis=HomeostasisManager(constraints),
        controller=controller,
        regulator=regulator,
        replay=ReplayBuffer(capacity=int(config["training"]["replay_capacity"]), seed=seed),
        safety=IndividualSafetyKernel(
            hard_parameter_cap=int(homeostatic["hard_parameter_cap"]),
            maximum_width_fraction=float(homeostatic["maximum_width_fraction"]),
        ),
    )


def _execute_decision(
    engine: StructuralEngine,
    orchestrator: LifetimeOrchestrator,
    decision: DevelopmentDecision,
    shadow_x: Tensor,
    shadow_y: Tensor,
    contract: VRAMContract,
    events: JsonlSink,
) -> dict[str, Any]:
    action = decision.selected_action
    model = cast(DynamicMLP, engine.state.model)
    engine.state.optimizer.zero_grad(set_to_none=True)
    if action in {DevelopmentAction.MARK_DORMANT, DevelopmentAction.REACTIVATE}:
        target = cast(str, decision.target_module_id)
        module = orchestrator.state.lifecycle.modules[target]
        active = action is DevelopmentAction.REACTIVATE
        _set_module_active(model, module.runtime_path, module.cohort_indices, active)
        try:
            orchestrator.record_logical_execution(decision)
        except Exception:
            _set_module_active(model, module.runtime_path, module.cohort_indices, not active)
            raise
        return {
            "executed": True,
            "committed": True,
            "rolled_back": False,
            "resource_rejected": False,
            "module_id": target,
        }

    estimated = _parameters_for_decision(model, decision)
    allowed, tier, estimated_peak = contract.mutation_preflight(
        next(model.parameters()).device, model, estimated
    )
    if not allowed:
        orchestrator.state.homeostasis.record_rollback(decision.global_step)
        return {
            "executed": False,
            "committed": False,
            "rolled_back": True,
            "resource_rejected": True,
            "reason": tier,
            "estimated_vram_peak_bytes": estimated_peak,
        }
    mutation_id = f"p3-{decision.global_step:09d}-{action.value.lower()}"
    if action is DevelopmentAction.WIDEN:
        old_width = model.hidden_width
        proposal = MutationProposal(
            mutation_id,
            StructuralAction.WIDEN,
            "hidden",
            new_size=old_width + decision.action_magnitude,
            optimizer_policy=OptimizerPolicy.ZERO_NEW_MOMENTS,
            source="EXTERNAL_FIXED_SCHEDULE",
        )
    elif action is DevelopmentAction.ADD_BLOCK:
        proposal = MutationProposal(
            mutation_id,
            StructuralAction.ADD_BLOCK,
            "hidden",
            optimizer_policy=OptimizerPolicy.ZERO_NEW_MOMENTS,
            source="EXTERNAL_FIXED_SCHEDULE",
        )
        old_width = model.hidden_width
    elif action is DevelopmentAction.PRUNE_COMPACT:
        target = cast(str, decision.target_module_id)
        vital = orchestrator.state.lifecycle.modules[target]
        proposal = MutationProposal(
            mutation_id,
            StructuralAction.PRUNE,
            vital.runtime_path or "hidden",
            indices=vital.cohort_indices,
            prune_kind=PruneKind.PHYSICAL,
            optimizer_policy=OptimizerPolicy.ZERO_NEW_MOMENTS,
            source="EXTERNAL_FIXED_SCHEDULE",
        )
        old_width = model.hidden_width
    else:
        raise ValueError(f"unsupported executed action {action}")
    result = engine.mutate(proposal, shadow_x, shadow_y)
    if not result.committed:
        orchestrator.state.homeostasis.record_rollback(decision.global_step)
        if action is DevelopmentAction.PRUNE_COMPACT:
            target = cast(str, decision.target_module_id)
            vital = orchestrator.state.lifecycle.modules[target]
            _set_module_active(model, vital.runtime_path, vital.cohort_indices, True)
            orchestrator.state.lifecycle.reactivate(
                target, decision.global_step, ("COMPACTION_ROLLBACK_REACTIVATE",)
            )
        return {
            "executed": False,
            "committed": False,
            "rolled_back": True,
            "resource_rejected": False,
            "reason": result.reason.value if result.reason else "UNKNOWN",
            "estimated_vram_peak_bytes": estimated_peak,
        }
    new_model = cast(DynamicMLP, engine.state.model)
    if action is DevelopmentAction.WIDEN:
        indices = tuple(range(old_width, new_model.hidden_width))
        module_id = f"cohort-{mutation_id}"
        orchestrator.record_birth(
            decision,
            module_id=module_id,
            module_type="WidthCohort",
            birth_mutation_id=mutation_id,
            unit_ids=tuple(f"hidden.unit.{mutation_id}.{index:04d}" for index in indices),
            parameter_ids=("hidden.weight", "hidden.bias", "output.weight"),
            runtime_path="hidden",
            cohort_indices=indices,
        )
    elif action is DevelopmentAction.ADD_BLOCK:
        block_index = len(new_model.blocks) - 1
        module_id = f"block-{mutation_id}"
        orchestrator.record_birth(
            decision,
            module_id=module_id,
            module_type="ResidualMLPBlock",
            birth_mutation_id=mutation_id,
            unit_ids=(),
            parameter_ids=tuple(
                name
                for name, _ in new_model.named_parameters()
                if name.startswith(f"blocks.{block_index}.")
            ),
            runtime_path=f"blocks.{block_index}",
        )
    else:
        module_id = cast(str, decision.target_module_id)
        removed = orchestrator.state.lifecycle.modules[module_id]
        orchestrator.record_compaction(decision, committed=True)
        _remap_registry_after_compaction(
            orchestrator.state.lifecycle,
            removed.runtime_path,
            removed.cohort_indices,
        )
    events.write(
        {
            "event": "VRAM_PREFLIGHT",
            "global_step": decision.global_step,
            "tier": tier,
            "estimated_peak_bytes": estimated_peak,
        }
    )
    return {
        "executed": True,
        "committed": True,
        "rolled_back": False,
        "resource_rejected": False,
        "module_id": module_id,
        "params_before": result.params_before,
        "params_after": result.params_after,
        "estimated_vram_peak_bytes": estimated_peak,
        "vram_tier": tier,
    }


def _set_module_active(
    model: DynamicMLP,
    runtime_path: str | None,
    cohort_indices: tuple[int, ...],
    active: bool,
) -> None:
    path = runtime_path or "hidden"
    if path == "hidden":
        valid = [index for index in cohort_indices if index < model.hidden_width]
        model.hidden_mask[valid] = 1.0 if active else 0.0
        return
    module = dict(model.named_modules()).get(path)
    if not isinstance(module, ResidualMLPBlock):
        raise KeyError(f"runtime module {path!r} is not an active residual block")
    module.set_active(active)


def _remap_registry_after_compaction(
    registry: LifecycleRegistry,
    runtime_path: str | None,
    removed_indices: tuple[int, ...],
) -> None:
    if runtime_path == "hidden":
        removed = set(removed_indices)
        for module in registry.modules.values():
            if module.runtime_path != "hidden" or module.lifecycle_state == "DEAD":
                continue
            module.cohort_indices = tuple(
                index - sum(removed_index < index for removed_index in removed)
                for index in module.cohort_indices
                if index not in removed
            )
        return
    if runtime_path is None or not runtime_path.startswith("blocks."):
        return
    removed_block = int(runtime_path.split(".")[1])
    for module in registry.modules.values():
        path = module.runtime_path
        if path is None or not path.startswith("blocks.") or module.lifecycle_state == "DEAD":
            continue
        index = int(path.split(".")[1])
        if index > removed_block:
            module.runtime_path = f"blocks.{index - 1}"


def _load_tasks(
    config: dict[str, Any], project_dir: Path, seed: int
) -> tuple[list[TaskData], dict[str, Any]]:
    if config["suite"] == "SYNTHETIC_CAPACITY":
        tasks: list[TaskData] = []
        order = (
            SyntheticTask.SIMPLE_LINEAR,
            SyntheticTask.XOR,
            SyntheticTask.SPIRAL,
            SyntheticTask.NOISY_SHIFT,
            SyntheticTask.RETURN_TO_SIMPLE,
        )
        for index, task in enumerate(order):
            train = generate_task(
                task, int(config["data"]["synthetic_train_examples"]), seed + index
            )
            validation = generate_task(
                task,
                int(config["data"]["synthetic_validation_examples"]),
                seed + 10_000 + index,
            )
            tasks.append(
                TaskData(
                    task.value,
                    train.observations,
                    train.targets,
                    validation.observations,
                    validation.targets,
                )
            )
        return tasks, {"generator": "SyntheticCapacitySuite", "sealed_test": False}
    data_dir = _resolve(project_dir, str(config["data"]["data_dir"]))
    split_manifest = _resolve(project_dir, str(config["data"]["split_manifest"]))
    repository = FashionMNISTRepository(data_dir, split_manifest)
    tasks = []
    for pair in cast(list[list[int]], config["data"]["class_pairs"]):
        class_pair = (int(pair[0]), int(pair[1]))
        train_x, train_y = _dataset_to_tensors(repository.dataset("train", class_pair))
        validation_x, validation_y = _dataset_to_tensors(
            repository.dataset("validation", class_pair)
        )
        tasks.append(
            TaskData(
                f"FMNIST_{class_pair[0]}_{class_pair[1]}",
                train_x,
                train_y,
                validation_x,
                validation_y,
            )
        )
    return tasks, {
        "dataset_hash": repository.dataset_hash,
        "split_hash": repository.manifest.split_hash,
        "split_seed": repository.manifest.seed,
        "sealed_test_loaded_during_training": False,
    }


def _load_sealed_tasks(config: dict[str, Any], project_dir: Path) -> list[TaskData]:
    """Única ruta que abre el test sellado; se llama tras completar entrenamiento."""
    data_dir = _resolve(project_dir, str(config["data"]["data_dir"]))
    split_manifest = _resolve(project_dir, str(config["data"]["split_manifest"]))
    repository = FashionMNISTRepository(data_dir, split_manifest)
    tasks: list[TaskData] = []
    for pair in cast(list[list[int]], config["data"]["class_pairs"]):
        class_pair = (int(pair[0]), int(pair[1]))
        sealed_x, sealed_y = _dataset_to_tensors(repository.dataset("sealed_test", class_pair))
        tasks.append(
            TaskData(
                f"FMNIST_{class_pair[0]}_{class_pair[1]}",
                torch.empty(0),
                torch.empty(0, dtype=torch.long),
                torch.empty(0),
                torch.empty(0, dtype=torch.long),
                sealed_x,
                sealed_y,
            )
        )
    return tasks


def _dataset_to_tensors(dataset: Dataset[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    loader = DataLoader(dataset, batch_size=2048, shuffle=False, num_workers=0)
    images: list[Tensor] = []
    labels: list[Tensor] = []
    for x, y in loader:
        images.append(x)
        labels.append(y)
    return torch.cat(images), torch.cat(labels)


def _evaluate(model: nn.Module, x: Tensor, y: Tensor) -> tuple[float, float]:
    training = model.training
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.inference_mode():
        for start in range(0, len(y), 2048):
            batch_x = x[start : start + 2048]
            batch_y = y[start : start + 2048]
            logits = model(batch_x)
            total_loss += float(
                nn.functional.cross_entropy(logits, batch_y, reduction="sum").item()
            )
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            count += len(batch_y)
    model.train(training)
    return total_loss / max(1, count), correct / max(1, count)


def _evaluate_seen_probes(
    model: DynamicMLP,
    tasks: list[TaskData],
    device: torch.device,
    probe_size: int,
) -> dict[str, float]:
    return {
        task.task_id: _evaluate(
            model,
            task.validation_x[:probe_size].to(device),
            task.validation_y[:probe_size].to(device),
        )[1]
        for task in tasks
    }


def _continual_pressure(current: dict[str, float], best: dict[str, float]) -> tuple[float, float]:
    drops = [max(0.0, best.get(task, score) - score) for task, score in current.items()]
    forgetting = max(drops, default=0.0)
    interference = sum(drops) / max(1, len(drops))
    return min(1.0, interference / 0.20), min(1.0, forgetting / 0.25)


def _novelty_signal(
    config: dict[str, Any],
    tasks: list[TaskData],
    task_index: int,
    task_step: int,
    validation_loss: float,
    loss_history: list[float],
) -> float:
    boundary_mode = str(config["data"].get("boundary_mode", "aware_debug"))
    temporal = math.exp(-task_step / max(1, 2 * int(config["training"]["development_interval"])))
    if boundary_mode == "aware_debug":
        return temporal if task_index else 0.0
    if task_index == 0:
        return 0.0
    previous = tasks[task_index - 1].train_x.float()
    current = tasks[task_index].train_x.float()
    mean_shift = float((current.mean() - previous.mean()).abs().item())
    scale = float(previous.std().item()) + 1e-6
    distribution_shift = min(1.0, mean_shift / scale)
    loss_shock = 0.0
    if loss_history:
        loss_shock = max(0.0, validation_loss - loss_history[-1]) / max(validation_loss, 1e-8)
    return min(1.0, max(distribution_shift, loss_shock) * temporal)


def _task_end_metrics(
    model: DynamicMLP, tasks: list[TaskData], device: torch.device
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for task in tasks:
        loss, accuracy = _evaluate(
            model, task.validation_x.to(device), task.validation_y.to(device)
        )
        results.append({"task_id": task.task_id, "loss": loss, "accuracy": accuracy})
    return results


def _sealed_evaluation(
    model: DynamicMLP, tasks: list[TaskData], device: torch.device
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for task in tasks:
        if task.sealed_x is None or task.sealed_y is None:
            continue
        loss, accuracy = _evaluate(model, task.sealed_x.to(device), task.sealed_y.to(device))
        results.append({"task_id": task.task_id, "loss": loss, "accuracy": accuracy})
    return results


def _gradient_ratios(model: DynamicMLP, registry: LifecycleRegistry) -> dict[str, float]:
    result: dict[str, float] = {}
    for module_id, vital in registry.modules.items():
        if vital.lifecycle_state in {"DORMANT", "DEAD"}:
            continue
        if vital.runtime_path == "hidden" and vital.cohort_indices:
            valid = [index for index in vital.cohort_indices if index < model.hidden_width]
            gradient = model.hidden.weight.grad
            if gradient is not None and valid:
                g = gradient[valid].norm()
                w = model.hidden.weight.detach()[valid].norm()
                result[module_id] = min(1.0, float((g / (w + 1e-12)).item()))
        elif vital.runtime_path:
            module = dict(model.named_modules()).get(vital.runtime_path)
            if module is None:
                continue
            gradients = [p.grad.reshape(-1) for p in module.parameters() if p.grad is not None]
            weights = [p.detach().reshape(-1) for p in module.parameters()]
            if gradients and weights:
                result[module_id] = min(
                    1.0,
                    float(
                        (torch.cat(gradients).norm() / (torch.cat(weights).norm() + 1e-12)).item()
                    ),
                )
    return result


def _largest_candidate_parameter_count(model: DynamicMLP, hard_cap: int) -> int:
    widen = parameter_count(model) + max(1, model.hidden_width // 4) * (
        model.input_features + 1 + model.consumer_width
    )
    add = parameter_count(model) + 2 * (model.hidden_width**2 + model.hidden_width)
    return min(hard_cap + 1, max(widen, add))


def _parameters_for_decision(model: DynamicMLP, decision: DevelopmentDecision) -> int:
    current = parameter_count(model)
    if decision.selected_action is DevelopmentAction.WIDEN:
        return current + decision.action_magnitude * (
            model.input_features + 1 + model.consumer_width
        )
    if decision.selected_action is DevelopmentAction.ADD_BLOCK:
        return current + 2 * (model.hidden_width**2 + model.hidden_width)
    if decision.selected_action is DevelopmentAction.PRUNE_COMPACT:
        return current
    return current


def _lifecycle_counts(registry: LifecycleRegistry) -> dict[str, int]:
    counts = {state.value: 0 for state in ModuleLifecycleState}
    for module in registry.modules.values():
        counts[module.lifecycle_state] += 1
    return counts


def _save_training_checkpoint(
    path: Path,
    engine: StructuralEngine,
    lifetime: LifetimeState,
    task_index: int,
    task_id: str,
    config: dict[str, Any],
) -> None:
    checkpoint_model = cast(DynamicMLP, engine.state.model)
    payload = {
        "schema_version": "3.0.0",
        "model_spec": {
            "input_features": checkpoint_model.input_features,
            "hidden_width": checkpoint_model.hidden_width,
            "classes": checkpoint_model.classes,
            "second_hidden_width": (
                checkpoint_model.second_hidden.out_features
                if checkpoint_model.second_hidden is not None
                else None
            ),
            "residual_blocks": len(checkpoint_model.blocks),
        },
        "model": engine.state.model.state_dict(),
        "optimizer": engine.state.optimizer.state_dict(),
        "architecture": engine.state.architecture.to_dict(),
        "engine_global_step": engine.state.global_step,
        "trainer_counters": engine.state.trainer_counters,
        "widen_records": {
            name: asdict(record) for name, record in engine.state.widen_records.items()
        },
        "lifetime": lifetime.state_dict(),
        "task_index": task_index,
        "task_id": task_id,
        "config_hash": canonical_sha256(config),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_training_checkpoint(
    path: Path, device: torch.device
) -> tuple[StructuralEngine, LifetimeState, dict[str, Any]]:
    """Restaura un checkpoint de frontera de tarea, incluida la anatomía dinámica."""
    payload = cast(dict[str, Any], torch.load(path, map_location=device, weights_only=False))
    if payload.get("schema_version") != "3.0.0":
        raise ValueError("unsupported Phase 3 training checkpoint")
    spec = cast(dict[str, Any], payload["model_spec"])
    model = DynamicMLP(
        int(spec["input_features"]),
        int(spec["hidden_width"]),
        int(spec["classes"]),
        (int(spec["second_hidden_width"]) if spec["second_hidden_width"] is not None else None),
    ).to(device)
    for _ in range(int(spec["residual_blocks"])):
        model.blocks.append(
            ResidualMLPBlock(model.hidden_width).to(
                device=device, dtype=next(model.parameters()).dtype
            )
        )
    model.load_state_dict(payload["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.load_state_dict(payload["optimizer"])
    architecture = _architecture_from_dict(payload["architecture"])
    engine = StructuralEngine(
        OrganismState(
            model=model,
            optimizer=optimizer,
            architecture=architecture,
            global_step=int(payload["engine_global_step"]),
            trainer_counters=dict(payload["trainer_counters"]),
            widen_records={
                name: WidenRecord(
                    target_module_id=record["target_module_id"],
                    consumer_module_id=record["consumer_module_id"],
                    original_width=int(record["original_width"]),
                    index_map=tuple(record["index_map"]),
                )
                for name, record in payload["widen_records"].items()
            },
        )
    )
    lifetime = LifetimeState.from_state_dict(payload["lifetime"])
    torch.set_rng_state(payload["torch_rng"].cpu())
    if device.type == "cuda" and payload["cuda_rng"]:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    metadata = {
        "task_index": int(payload["task_index"]),
        "task_id": str(payload["task_id"]),
        "config_hash": str(payload["config_hash"]),
    }
    return engine, lifetime, metadata


def _architecture_from_dict(payload: dict[str, Any]) -> ArchitectureSnapshot:
    return ArchitectureSnapshot(
        architecture_version=int(payload["architecture_version"]),
        modules=tuple(ModuleIdentity(**item) for item in payload["modules"]),
        units=tuple(UnitIdentity(**item) for item in payload["units"]),
        parameters=tuple(ParameterIdentity(**item) for item in payload["parameters"]),
        retired_unit_ids=tuple(payload["retired_unit_ids"]),
    )


def _resolve(project_dir: Path, raw: str) -> Path:
    path = Path(os.path.expandvars(raw))
    return path if path.is_absolute() else (project_dir / path).resolve()


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot JSON encode {type(value).__name__}")
