"""Model-agnostic supervised loop. No structural logic is allowed here."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from neurodev.core.events import Event, EventType, ScopeType
from neurodev.core.safety import SafetyKernel
from neurodev.core.state import TrainerState
from neurodev.metrics.classification import ClassificationAccumulator
from neurodev.metrics.compute import throughput
from neurodev.models.factory import StaticOrganism
from neurodev.observability.event_store import EventStore
from neurodev.observability.metric_store import MetricStore
from neurodev.observability.schemas import MetricRecord
from neurodev.training.checkpoint import save_checkpoint


class TrainingDisabledError(PermissionError):
    pass


def require_training_permission(*, config_enabled: bool, execute_requested: bool) -> None:
    if not config_enabled or not execute_requested:
        raise TrainingDisabledError(
            "training is disabled: it requires runtime.training_enabled=true and --execute"
        )


class SupervisedTrainer:
    def __init__(
        self,
        *,
        run_id: str,
        organism: StaticOrganism,
        optimizer: Optimizer,
        device: torch.device,
        safety: SafetyKernel,
        config_hash: str,
        event_store: EventStore,
        metric_store: MetricStore,
        checkpoint_dir: Path,
        num_classes: int,
        scheduler: Any = None,
        amp_scaler: Any = None,
        amp_enabled: bool = False,
    ) -> None:
        self.run_id = run_id
        self.organism = organism
        self.optimizer = optimizer
        self.device = device
        self.safety = safety
        self.config_hash = config_hash
        self.event_store = event_store
        self.metric_store = metric_store
        self.checkpoint_dir = checkpoint_dir
        self.num_classes = num_classes
        self.scheduler = scheduler
        self.amp_scaler = amp_scaler
        self.amp_enabled = amp_enabled
        self.state = TrainerState()
        self.criterion = nn.CrossEntropyLoss()

    def fit(
        self,
        loader: DataLoader[Any],
        *,
        epochs: int,
        task_id: str,
        training_split: str = "train",
        checkpoint_every_steps: int = 0,
        evaluate_every_steps: int = 0,
        evaluation_callback: Callable[[int, int], None] | None = None,
    ) -> TrainerState:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if evaluate_every_steps < 0:
            raise ValueError("evaluate_every_steps cannot be negative")
        if evaluate_every_steps and evaluation_callback is None:
            raise ValueError(
                "evaluation_callback is required when evaluate_every_steps is positive"
            )
        self.safety.authorize_training_split(training_split)
        self.state.current_task = task_id
        self.event_store.append(
            Event(
                run_id=self.run_id,
                event_type=EventType.TRAINING_STARTED,
                scope_type=ScopeType.TASK,
                scope_id=task_id,
                task_id=task_id,
                global_step=self.state.global_step,
            )
        )
        self.organism.to(self.device)
        self.organism.train()
        for epoch in range(self.state.epoch, epochs):
            self.state.epoch = epoch
            set_epoch = getattr(loader.sampler, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)
            self._train_epoch(
                loader,
                checkpoint_every_steps,
                evaluate_every_steps,
                evaluation_callback,
            )
            if self.scheduler is not None:
                self.scheduler.step()
            self.state.batch_in_epoch = 0
        self.state.epoch = epochs
        if (
            checkpoint_every_steps == 0
            or self.state.global_step % checkpoint_every_steps != 0
        ):
            self.save_checkpoint()
        return self.state

    def _train_epoch(
        self,
        loader: DataLoader[Any],
        checkpoint_every_steps: int,
        evaluate_every_steps: int,
        evaluation_callback: Callable[[int, int], None] | None,
    ) -> None:
        started = time.perf_counter()
        training_elapsed = 0.0
        accumulator = ClassificationAccumulator(self.num_classes)
        for batch_index, (observations, targets) in enumerate(loader):
            if batch_index < self.state.batch_in_epoch:
                continue
            cuda_start = None
            cuda_end = None
            if self.device.type == "cuda":
                cuda_start = torch.cuda.Event(  # type: ignore[no-untyped-call]
                    enable_timing=True
                )
                cuda_end = torch.cuda.Event(  # type: ignore[no-untyped-call]
                    enable_timing=True
                )
                cuda_start.record()
            observations = observations.to(self.device)
            targets = targets.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type,
                enabled=self.amp_enabled,
            ):
                logits: Tensor = self.organism(observations)
                loss = self.criterion(logits, targets)
            accumulator.update(logits, targets, mean_loss=float(loss.detach()))
            if self.amp_scaler is None:
                loss.backward()
                self.optimizer.step()
            else:
                self.amp_scaler.scale(loss).backward()
                self.amp_scaler.step(self.optimizer)
                self.amp_scaler.update()
            gpu_elapsed = 0.0
            if cuda_start is not None and cuda_end is not None:
                cuda_end.record()
                cuda_end.synchronize()
                gpu_elapsed = float(cuda_start.elapsed_time(cuda_end)) / 1000.0

            batch_size = int(targets.shape[0])
            self.state.global_step += 1
            self.state.batch_in_epoch = batch_index + 1
            resources = self.organism.resources
            resources.global_step = self.state.global_step
            resources.samples_processed += batch_size
            batch_elapsed = time.perf_counter() - started
            training_elapsed += batch_elapsed
            resources.wall_time_seconds += batch_elapsed
            resources.gpu_time_seconds += gpu_elapsed
            # Dense backward is estimated as roughly twice the forward compute.
            resources.estimated_flops += (
                3 * self.organism.forward_flops_per_sample * batch_size
            )
            self.organism.measure_device_memory()
            self.safety.validate_usage(resources)
            if checkpoint_every_steps and self.state.global_step % checkpoint_every_steps == 0:
                self.save_checkpoint()
            if (
                evaluation_callback is not None
                and evaluate_every_steps
                and self.state.global_step % evaluate_every_steps == 0
            ):
                evaluation_callback(self.state.global_step, self.state.epoch + 1)
            # Callback evaluation accounts for its own resources. Resetting here prevents
            # the next batch from counting that time for a second time.
            started = time.perf_counter()

        metrics = accumulator.compute()
        resources = self.organism.resources
        for metric_name, metric_value in metrics.items():
            self.metric_store.append(
                MetricRecord(
                    run_id=self.run_id,
                    global_step=self.state.global_step,
                    epoch=self.state.epoch + 1,
                    task_id=self.state.current_task,
                    trained_through_task=self.state.current_task,
                    split="train",
                    metric_name=metric_name,
                    metric_value=metric_value,
                    params_total=resources.params_total,
                    params_active=resources.params_active,
                    estimated_flops=resources.estimated_flops,
                    vram_current_bytes=resources.vram_current_bytes,
                    vram_peak_bytes=resources.vram_peak_bytes,
                    gpu_time_seconds=resources.gpu_time_seconds,
                    wall_time_seconds=resources.wall_time_seconds,
                    samples_processed=resources.samples_processed,
                    throughput_samples_second=throughput(
                        accumulator.sample_count, training_elapsed
                    ),
                )
            )
        self.event_store.append(
            Event(
                run_id=self.run_id,
                event_type=EventType.TRAINING_EPOCH_COMPLETED,
                scope_type=ScopeType.TASK,
                scope_id=self.state.current_task or "unknown_task",
                task_id=self.state.current_task,
                global_step=self.state.global_step,
                payload={
                    "epoch": self.state.epoch + 1,
                    "metrics": metrics,
                    "samples": accumulator.sample_count,
                    "wall_time_seconds": training_elapsed,
                },
            )
        )

    def save_checkpoint(self) -> Path:
        path = self.checkpoint_dir / f"step_{self.state.global_step:06d}.pt"
        save_checkpoint(
            path,
            model=self.organism,
            optimizer=self.optimizer,
            trainer_state=self.state,
            resource_usage=self.organism.resources,
            architecture=self.organism.architecture_spec,
            config_hash=self.config_hash,
            scheduler=self.scheduler,
            amp_scaler=self.amp_scaler,
        )
        self.event_store.append(
            Event(
                run_id=self.run_id,
                event_type=EventType.CHECKPOINT_SAVED,
                scope_type=ScopeType.ORGANISM,
                scope_id=self.organism.spec.organism_id,
                task_id=self.state.current_task,
                global_step=self.state.global_step,
                after_hash=self.organism.architecture_spec.architecture_hash,
                payload={"path": str(path)},
            )
        )
        return path
