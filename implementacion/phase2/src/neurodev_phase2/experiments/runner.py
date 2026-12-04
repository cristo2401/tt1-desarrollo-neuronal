"""Runner reproducible para schedules estructurales externos sobre Fashion-MNIST."""

from __future__ import annotations

import json
import math
import os
import platform
import socket
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.core.budget import ResourceUsage
from neurodev.core.events import Event, EventType, ScopeType
from neurodev.core.ids import new_run_id
from neurodev.core.specs import SeedSpec
from neurodev.metrics.classification import (
    ClassificationAccumulator,
    steps_to_threshold,
    training_auc,
)
from neurodev.metrics.compute import throughput
from neurodev.observability.event_store import EventStore
from neurodev.observability.hashing import canonical_sha256
from neurodev.observability.metric_store import MetricStore
from neurodev.observability.schemas import MetricRecord
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from neurodev.training.reproducibility import (
    EpochSeededRandomSampler,
    configure_reproducibility,
    dataloader_generator,
)
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader

from neurodev_phase2.development.actions import (
    DuplicateSelection,
    OptimizerPolicy,
    PruneKind,
    StructuralAction,
    WidenInitialization,
)
from neurodev_phase2.development.checkpoint import save_structural_checkpoint
from neurodev_phase2.development.engine import (
    StructuralEngine,
    StructuralSafetyKernel,
    _estimate_forward_flops,
)
from neurodev_phase2.development.events import JsonlStructuralEvents
from neurodev_phase2.development.history import ArchitectureHistoryStore
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import (
    MutationExecutionContext,
    OrganismState,
)
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.models.small_cnn import SmallCNN
from neurodev_phase2.morphisms.compaction import parameter_count


@dataclass(frozen=True, slots=True)
class StepObservation:
    global_step: int
    epoch: int
    loss: float
    gradient_norm: float
    parameters: int
    architecture_version: int


class StepObservationStore:
    def __init__(self, path: Path, flush_every: int = 100) -> None:
        self.path = path
        self.flush_every = flush_every
        self.buffer: list[StepObservation] = []
        self.records: list[StepObservation] = []

    def append(self, record: StepObservation) -> None:
        self.records.append(record)
        self.buffer.append(record)
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for record in self.buffer:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        self.buffer.clear()


def load_config(path: Path, overrides: tuple[str, ...]) -> dict[str, Any]:
    config = OmegaConf.load(path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    payload = OmegaConf.to_container(config, resolve=True, enum_to_str=True)
    if not isinstance(payload, dict):
        raise TypeError("Phase 2 config must resolve to a mapping")
    return cast(dict[str, Any], payload)


def validate_training_config(config: dict[str, Any]) -> dict[str, Any]:
    if config["decision_source"] != "EXTERNAL_FIXED_SCHEDULE":
        raise ValueError("Phase 2 requires an external fixed schedule")
    condition_name = str(config["condition"])
    conditions = cast(dict[str, Any], config["conditions"])
    if condition_name not in conditions:
        raise ValueError(f"unknown Phase 2 condition {condition_name!r}")
    condition = cast(dict[str, Any], conditions[condition_name])
    schedule = cast(list[dict[str, Any]], condition["schedule"])
    steps = [int(item["step"]) for item in schedule]
    if steps != sorted(steps):
        raise ValueError("mutation steps must be ordered")
    max_train_steps = int(config["training"]["epochs"]) * math.ceil(
        42_000 / int(config["training"]["batch_size"])
    )
    if any(step <= 0 or step >= max_train_steps for step in steps):
        raise ValueError("mutation step is outside the training trajectory")
    if config["data"]["sealed_test"] in {
        config["data"]["train_split"],
        config["data"]["validation_split"],
    }:
        raise ValueError("sealed_test cannot be used by the training protocol")
    return condition


def execute(config: dict[str, Any], project_dir: Path) -> Path:
    condition = validate_training_config(config)
    if not bool(config["runtime"]["training_enabled"]):
        raise PermissionError("runtime.training_enabled=true is required")
    device = torch.device(str(config["runtime"]["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seeds = SeedSpec(
        python=int(config["runtime"]["seed_python"]),
        numpy=int(config["runtime"]["seed_numpy"]),
        torch_cpu=int(config["runtime"]["seed_torch_cpu"]),
        torch_cuda=int(config["runtime"]["seed_torch_cuda"]),
        dataloader=int(config["runtime"]["seed_dataloader"]),
    )
    configure_reproducibility(seeds, deterministic=bool(config["runtime"]["deterministic"]))
    data_dir = _resolve(project_dir, str(config["data"]["data_dir"]))
    split_manifest = _resolve(project_dir, str(config["data"]["split_manifest"]))
    repository = FashionMNISTRepository(data_dir, split_manifest)
    run_id = str(new_run_id())
    runs_dir = _resolve(project_dir, str(config["logging"]["runs_dir"]))
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    config_hash = canonical_sha256(config)
    (run_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(config), resolve=True), encoding="utf-8"
    )
    model = _build_model(cast(dict[str, Any], condition["model"])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["learning_rate"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
    )
    widenable = ("hidden",) if isinstance(model, DynamicMLP) else ("conv1",)
    architecture = initial_snapshot(model, widenable)
    state = OrganismState(model, optimizer, architecture)
    history = ArchitectureHistoryStore(run_dir / "architectures")
    history.append(architecture)
    event_store = EventStore(run_dir / "events.jsonl", fsync=bool(config["logging"]["event_fsync"]))
    structural_events = JsonlStructuralEvents(run_dir / "events.jsonl", run_id)
    engine = StructuralEngine(
        state,
        safety=StructuralSafetyKernel(
            hard_parameter_cap=int(config["structural"]["hard_parameter_cap"]),
            cpu_float64_tolerance=float(config["structural"]["cpu_float64_tolerance"]),
            float32_tolerance=float(config["structural"]["gpu_float32_tolerance"]),
            float32_relative_tolerance=float(
                config["structural"]["gpu_float32_relative_tolerance"]
            ),
            max_loss_shock=float(config["structural"]["max_loss_shock"]),
        ),
        events=structural_events,
        history_dir=run_dir / "architectures",
    )
    registry_path = _resolve(project_dir, str(config["phase1_evidence"]["registry"]))
    manifest = _manifest(
        run_id,
        config,
        config_hash,
        repository,
        model,
        device,
        registry_path,
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    event_store.append(Event(run_id, EventType.RUN_STARTED, ScopeType.RUN, run_id))
    event_store.append(
        Event(
            run_id,
            EventType.DATA_SPLIT_CREATED,
            ScopeType.TASK,
            "FMNIST_STANDARD",
            payload={
                "dataset_hash": repository.dataset_hash,
                "split_hash": repository.manifest.split_hash,
                "sealed_test_accessed": False,
            },
        )
    )
    resources = ResourceUsage(
        params_total=parameter_count(model), params_active=parameter_count(model)
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    shadow_observations, shadow_targets = _shadow_batch(
        repository,
        int(config["structural"]["shadow_batch_size"]),
        device,
    )
    train_loader = _loader(repository.dataset("train"), config, seeds, shuffle=True)
    validation_loader = _loader(repository.dataset("validation"), config, seeds, shuffle=False)
    step_store = StepObservationStore(run_dir / "step_metrics.jsonl")
    mutations: list[dict[str, Any]] = []
    validation_history: list[tuple[int, float]] = []
    schedule_by_step: dict[int, list[dict[str, Any]]] = {}
    for item in cast(list[dict[str, Any]], condition["schedule"]):
        schedule_by_step.setdefault(int(item["step"]), []).append(item)
    training_started = time.perf_counter()
    try:
        with MetricStore(
            run_dir / "metrics",
            flush_every=int(config["logging"]["metric_flush_every"]),
        ) as metric_store:
            event_store.append(
                Event(
                    run_id,
                    EventType.TRAINING_STARTED,
                    ScopeType.TASK,
                    "FMNIST_STANDARD",
                )
            )
            for epoch in range(int(config["training"]["epochs"])):
                set_epoch = getattr(train_loader.sampler, "set_epoch", None)
                if callable(set_epoch):
                    set_epoch(epoch)
                accumulator = ClassificationAccumulator(10)
                epoch_started = time.perf_counter()
                for observations, targets in train_loader:
                    batch_started = time.perf_counter()
                    observations = observations.to(device)
                    targets = targets.to(device)
                    engine.state.optimizer.zero_grad(set_to_none=True)
                    gpu_start, gpu_end = _cuda_events(device)
                    logits = engine.state.model(observations)
                    loss = nn.CrossEntropyLoss()(logits, targets)
                    accumulator.update(logits, targets, mean_loss=float(loss.detach()))
                    loss.backward()
                    gradient_norm = _gradient_norm(engine.state.model)
                    engine.state.optimizer.step()
                    gpu_seconds = _finish_cuda_events(gpu_start, gpu_end)
                    batch_size = int(targets.shape[0])
                    engine.state.global_step += 1
                    resources.global_step = engine.state.global_step
                    resources.samples_processed += batch_size
                    resources.gpu_time_seconds += gpu_seconds
                    resources.wall_time_seconds += time.perf_counter() - batch_started
                    resources.estimated_flops += (
                        3 * _estimate_forward_flops(engine.state.model, observations) * batch_size
                    )
                    _measure_memory(resources, device)
                    _validate_budget(resources, config)
                    step_store.append(
                        StepObservation(
                            engine.state.global_step,
                            epoch + 1,
                            float(loss.detach()),
                            gradient_norm,
                            parameter_count(engine.state.model),
                            engine.state.architecture.architecture_version,
                        )
                    )
                    scheduled_actions = schedule_by_step.get(engine.state.global_step, [])
                    for scheduled in scheduled_actions:
                        mutation = _execute_mutation(
                            engine,
                            structural_events,
                            scheduled,
                            shadow_observations,
                            shadow_targets,
                            run_dir,
                            config_hash,
                        )
                        mutations.append(mutation)
                        resources.params_total = parameter_count(engine.state.model)
                        resources.params_active = resources.params_total
                    checkpoint_interval = int(config["training"]["checkpoint_every_steps"])
                    if checkpoint_interval and engine.state.global_step % checkpoint_interval == 0:
                        save_structural_checkpoint(
                            run_dir / "checkpoints" / f"step_{engine.state.global_step:06d}.pt",
                            engine.state,
                            metadata={"config_hash": config_hash},
                        )
                    evaluation_interval = int(config["training"]["evaluate_every_steps"])
                    if evaluation_interval and engine.state.global_step % evaluation_interval == 0:
                        metrics = _evaluate(
                            engine,
                            validation_loader,
                            device,
                            resources,
                            metric_store,
                            event_store,
                            run_id,
                            epoch + 1,
                        )
                        validation_history.append((engine.state.global_step, metrics["accuracy"]))
                _record_metrics(
                    metric_store,
                    run_id,
                    engine,
                    resources,
                    epoch + 1,
                    "train",
                    accumulator.compute(),
                    throughput(
                        accumulator.sample_count,
                        time.perf_counter() - epoch_started,
                    ),
                )
                event_store.append(
                    Event(
                        run_id,
                        EventType.TRAINING_EPOCH_COMPLETED,
                        ScopeType.TASK,
                        "FMNIST_STANDARD",
                        global_step=engine.state.global_step,
                        payload={
                            "epoch": epoch + 1,
                            "metrics": accumulator.compute(),
                            "architecture_version": (
                                engine.state.architecture.architecture_version
                            ),
                        },
                    )
                )
            final_metrics = _evaluate(
                engine,
                validation_loader,
                device,
                resources,
                metric_store,
                event_store,
                run_id,
                int(config["training"]["epochs"]),
            )
            validation_history.append((engine.state.global_step, final_metrics["accuracy"]))
        step_store.flush()
        final_checkpoint = run_dir / "checkpoints" / f"step_{engine.state.global_step:06d}_final.pt"
        save_structural_checkpoint(
            final_checkpoint,
            engine.state,
            metadata={"config_hash": config_hash, "condition": config["condition"]},
        )
        summary = _summary(
            config,
            final_metrics,
            validation_history,
            step_store.records,
            mutations,
            resources,
            final_checkpoint,
            time.perf_counter() - training_started,
        )
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        event_store.append(
            Event(
                run_id,
                EventType.RUN_FINISHED,
                ScopeType.RUN,
                run_id,
                global_step=engine.state.global_step,
                payload={"status": "COMPLETED", "summary": summary},
            )
        )
        return run_dir
    except Exception as error:
        step_store.flush()
        event_store.append(
            Event(
                run_id,
                EventType.RUN_FAILED,
                ScopeType.RUN,
                run_id,
                global_step=engine.state.global_step,
                status="FAILURE",
                reason=type(error).__name__,
                payload={"message": str(error)},
            )
        )
        raise


def _build_model(model_config: dict[str, Any]) -> nn.Module:
    kind = str(model_config["kind"])
    if kind == "mlp":
        return DynamicMLP(
            784,
            int(model_config["hidden_width"]),
            10,
            second_hidden_width=int(model_config["second_hidden_width"]),
        )
    if kind == "cnn":
        return SmallCNN(
            int(model_config["conv1_channels"]),
            int(model_config["conv2_channels"]),
            10,
        )
    raise ValueError(f"unknown model kind {kind!r}")


def _loader(
    dataset: Any,
    config: dict[str, Any],
    seeds: SeedSpec,
    *,
    shuffle: bool,
) -> DataLoader[Any]:
    sampler = EpochSeededRandomSampler(dataset, seed=seeds.dataloader) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        sampler=sampler,
        shuffle=False,
        num_workers=int(config["runtime"]["num_workers"]),
        pin_memory=bool(config["runtime"]["pin_memory"]),
        generator=dataloader_generator(seeds.dataloader),
    )


def _shadow_batch(
    repository: FashionMNISTRepository, count: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    validation = repository.dataset("validation")
    examples = [validation[index] for index in range(count)]
    return (
        torch.stack([item[0] for item in examples]).to(device),
        torch.stack([item[1] for item in examples]).to(device),
    )


def _execute_mutation(
    engine: StructuralEngine,
    events: JsonlStructuralEvents,
    scheduled: dict[str, Any],
    shadow_observations: Tensor,
    shadow_targets: Tensor,
    run_dir: Path,
    config_hash: str,
) -> dict[str, Any]:
    engine.state.optimizer.zero_grad(set_to_none=True)
    step = engine.state.global_step
    mutation_id = str(scheduled["mutation_id"])
    save_structural_checkpoint(
        run_dir / "checkpoints" / f"step_{step:06d}_{mutation_id}_pre.pt",
        engine.state,
        metadata={"config_hash": config_hash, "boundary": "pre_mutation"},
    )
    indices = tuple(int(item) for item in scheduled.get("indices", []))
    if "prune_first_k" in scheduled:
        indices = tuple(range(int(scheduled["prune_first_k"])))
    proposal = MutationProposal(
        mutation_id=mutation_id,
        action=StructuralAction(str(scheduled["action"])),
        target_module_id=scheduled.get("target"),
        new_size=(int(scheduled["new_size"]) if "new_size" in scheduled else None),
        indices=indices,
        selection=DuplicateSelection(str(scheduled.get("selection", "ROUND_ROBIN"))),
        seed=int(scheduled.get("seed", 0)),
        prune_kind=PruneKind(str(scheduled.get("prune_kind", "PHYSICAL"))),
        optimizer_policy=OptimizerPolicy(
            str(scheduled.get("optimizer_policy", "ZERO_NEW_MOMENTS"))
        ),
        widen_initialization=WidenInitialization(
            str(scheduled.get("initialization", "FUNCTION_PRESERVING"))
        ),
    )
    events.global_step = step
    result = engine.mutate(
        proposal,
        shadow_observations,
        shadow_targets,
        MutationExecutionContext(),
    )
    save_structural_checkpoint(
        run_dir / "checkpoints" / f"step_{step:06d}_{mutation_id}_{result.state.value.lower()}.pt",
        engine.state,
        metadata={"config_hash": config_hash, "boundary": "post_mutation"},
    )
    report = result.shadow_report
    return {
        "mutation_id": mutation_id,
        "step": step,
        "action": proposal.action.value,
        "optimizer_policy": proposal.optimizer_policy.value,
        "state": result.state.value,
        "committed": result.committed,
        "reason": result.reason.value if result.reason else None,
        "params_before": result.params_before,
        "params_after": result.params_after,
        "architecture_hash_before": result.architecture_hash_before,
        "architecture_hash_after": result.architecture_hash_after,
        "shadow": asdict(report) if report is not None else None,
    }


@torch.inference_mode()
def _evaluate(
    engine: StructuralEngine,
    loader: DataLoader[Any],
    device: torch.device,
    resources: ResourceUsage,
    metric_store: MetricStore,
    event_store: EventStore,
    run_id: str,
    epoch: int,
) -> dict[str, float]:
    was_training = engine.state.model.training
    engine.state.model.eval()
    accumulator = ClassificationAccumulator(10)
    started = time.perf_counter()
    gpu_start, gpu_end = _cuda_events(device)
    for observations, targets in loader:
        observations = observations.to(device)
        targets = targets.to(device)
        logits = engine.state.model(observations)
        loss = nn.CrossEntropyLoss()(logits, targets)
        accumulator.update(logits, targets, mean_loss=float(loss))
    gpu_seconds = _finish_cuda_events(gpu_start, gpu_end)
    elapsed = time.perf_counter() - started
    if was_training:
        engine.state.model.train()
    resources.samples_processed += accumulator.sample_count
    resources.gpu_time_seconds += gpu_seconds
    resources.wall_time_seconds += elapsed
    resources.estimated_flops += (
        _estimate_forward_flops(engine.state.model, torch.empty(1, 1, 28, 28))
        * accumulator.sample_count
    )
    _measure_memory(resources, device)
    metrics = accumulator.compute()
    _record_metrics(
        metric_store,
        run_id,
        engine,
        resources,
        epoch,
        "validation",
        metrics,
        throughput(accumulator.sample_count, elapsed),
    )
    event_store.append(
        Event(
            run_id,
            EventType.EVALUATION_COMPLETED,
            ScopeType.TASK,
            "FMNIST_STANDARD",
            global_step=engine.state.global_step,
            payload={
                "epoch": epoch,
                "split": "validation",
                "metrics": metrics,
                "architecture_version": engine.state.architecture.architecture_version,
            },
        )
    )
    return metrics


def _record_metrics(
    store: MetricStore,
    run_id: str,
    engine: StructuralEngine,
    resources: ResourceUsage,
    epoch: int,
    split: str,
    metrics: dict[str, float],
    samples_per_second: float,
) -> None:
    params = parameter_count(engine.state.model)
    for name, value in metrics.items():
        store.append(
            MetricRecord(
                run_id=run_id,
                global_step=engine.state.global_step,
                epoch=epoch,
                task_id="FMNIST_STANDARD",
                trained_through_task=None,
                split=split,
                metric_name=name,
                metric_value=value,
                params_total=params,
                params_active=params,
                estimated_flops=resources.estimated_flops,
                vram_current_bytes=resources.vram_current_bytes,
                vram_peak_bytes=resources.vram_peak_bytes,
                gpu_time_seconds=resources.gpu_time_seconds,
                wall_time_seconds=resources.wall_time_seconds,
                samples_processed=resources.samples_processed,
                throughput_samples_second=samples_per_second,
            )
        )


def _summary(
    config: dict[str, Any],
    final_metrics: dict[str, float],
    validation_history: list[tuple[int, float]],
    steps: list[StepObservation],
    mutations: list[dict[str, Any]],
    resources: ResourceUsage,
    final_checkpoint: Path,
    process_wall_seconds: float,
) -> dict[str, Any]:
    unique_history = sorted(dict(validation_history).items())
    best_step, best_accuracy = max(unique_history, key=lambda item: item[1])
    window = int(config["training"]["recovery_window"])
    delta = float(config["training"]["recovery_loss_delta"])
    mutation_dynamics = [
        _mutation_dynamics(steps, int(item["step"]), window, delta)
        | {"mutation_id": item["mutation_id"]}
        for item in mutations
    ]
    return {
        "condition": config["condition"],
        "seed_profile": config["runtime"]["seed_profile"],
        "validation": final_metrics,
        "best_validation_accuracy": best_accuracy,
        "best_validation_step": best_step,
        "validation_auc": training_auc(unique_history),
        "steps_to_accuracy_threshold": steps_to_threshold(
            unique_history, float(config["training"]["accuracy_threshold"])
        ),
        "mutations": mutations,
        "mutation_dynamics": mutation_dynamics,
        "final_architecture_version": (
            max((record.architecture_version for record in steps), default=0)
        ),
        "final_parameters": steps[-1].parameters,
        "resources": resources.as_dict(),
        "process_wall_seconds": process_wall_seconds,
        "final_checkpoint": str(final_checkpoint),
        "sealed_test_accessed": False,
    }


def _mutation_dynamics(
    records: list[StepObservation], step: int, window: int, delta: float
) -> dict[str, Any]:
    before = [record for record in records if step - window < record.global_step <= step]
    after = [record for record in records if step < record.global_step <= step + window]
    pre_loss = sum(record.loss for record in before) / len(before) if before else None
    post_loss = sum(record.loss for record in after) / len(after) if after else None
    recovery_step: int | None = None
    if pre_loss is not None:
        post_records = [record for record in records if record.global_step > step]
        for index in range(window, len(post_records) + 1):
            segment = post_records[index - window : index]
            if sum(record.loss for record in segment) / window <= pre_loss + delta:
                recovery_step = segment[-1].global_step - step
                break
    return {
        "pre_loss_mean": pre_loss,
        "post_loss_mean": post_loss,
        "loss_shock": (
            post_loss - pre_loss if pre_loss is not None and post_loss is not None else None
        ),
        "pre_gradient_norm_mean": (
            sum(record.gradient_norm for record in before) / len(before) if before else None
        ),
        "post_gradient_norm_mean": (
            sum(record.gradient_norm for record in after) / len(after) if after else None
        ),
        "steps_to_recovery": recovery_step,
    }


def _gradient_norm(model: nn.Module) -> float:
    squared = torch.zeros((), device=next(model.parameters()).device)
    for parameter in model.parameters():
        if parameter.grad is not None:
            squared += parameter.grad.detach().float().square().sum()
    return float(squared.sqrt())


def _cuda_events(
    device: torch.device,
) -> tuple[torch.cuda.Event | None, torch.cuda.Event | None]:
    if device.type != "cuda":
        return None, None
    start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
    end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
    start.record()
    return start, end


def _finish_cuda_events(start: torch.cuda.Event | None, end: torch.cuda.Event | None) -> float:
    if start is None or end is None:
        return 0.0
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / 1000.0


def _measure_memory(resources: ResourceUsage, device: torch.device) -> None:
    if device.type != "cuda":
        resources.vram_current_bytes = 0
        resources.vram_peak_bytes = 0
        return
    resources.vram_current_bytes = torch.cuda.memory_allocated(device)
    resources.vram_peak_bytes = torch.cuda.max_memory_allocated(device)


def _validate_budget(resources: ResourceUsage, config: dict[str, Any]) -> None:
    budget = config["budget"]
    checks = (
        (resources.vram_peak_bytes, int(budget["max_vram_bytes"]), "VRAM"),
        (resources.gpu_time_seconds, float(budget["max_gpu_seconds"]), "GPU time"),
        (resources.wall_time_seconds, float(budget["max_wall_seconds"]), "wall time"),
        (resources.global_step, int(budget["max_steps"]), "steps"),
    )
    for current, maximum, label in checks:
        if current > maximum:
            raise RuntimeError(f"{label} budget exceeded: {current} > {maximum}")


def _manifest(
    run_id: str,
    config: dict[str, Any],
    config_hash: str,
    repository: FashionMNISTRepository,
    model: nn.Module,
    device: torch.device,
    registry_path: Path,
) -> dict[str, Any]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    seed_profile = str(config["runtime"]["seed_profile"])
    evidence = registry["seeds"].get(seed_profile, {})
    return {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "phase": "P2_STRUCTURAL_ENGINE",
        "experiment_id": config["experiment_id"],
        "condition": config["condition"],
        "config_hash": config_hash,
        "dataset_hash": repository.dataset_hash,
        "split_hash": repository.manifest.split_hash,
        "initial_parameters": parameter_count(model),
        "initial_architecture_hash": initial_snapshot(
            model, ("hidden",) if isinstance(model, DynamicMLP) else ("conv1",)
        ).architecture_hash,
        "phase1_baselines": evidence,
        "phase1_registry": str(registry_path),
        "seed_profile": seed_profile,
        "seed_python": config["runtime"]["seed_python"],
        "seed_numpy": config["runtime"]["seed_numpy"],
        "seed_torch_cpu": config["runtime"]["seed_torch_cpu"],
        "seed_torch_cuda": config["runtime"]["seed_torch_cuda"],
        "seed_dataloader": config["runtime"]["seed_dataloader"],
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"),
        "hostname": socket.gethostname(),
        "command": " ".join(sys.argv),
        "pid": os.getpid(),
    }


def _resolve(project_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (project_dir / path).resolve()
