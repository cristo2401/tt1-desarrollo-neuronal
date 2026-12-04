"""Side-effect-controlled evaluator shared by standard and continual baselines."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from neurodev.core.events import Event, EventType, ScopeType
from neurodev.core.safety import SafetyKernel
from neurodev.metrics.classification import ClassificationAccumulator
from neurodev.metrics.compute import throughput
from neurodev.models.factory import StaticOrganism
from neurodev.observability.event_store import EventStore
from neurodev.observability.metric_store import MetricStore
from neurodev.observability.schemas import MetricRecord


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    task_id: str
    split: str
    metrics: dict[str, float]
    samples: int
    wall_time_seconds: float


class Evaluator:
    def __init__(
        self,
        *,
        run_id: str,
        organism: StaticOrganism,
        device: torch.device,
        num_classes: int,
        event_store: EventStore | None = None,
        metric_store: MetricStore | None = None,
        safety: SafetyKernel | None = None,
    ) -> None:
        self.run_id = run_id
        self.organism = organism
        self.device = device
        self.num_classes = num_classes
        self.event_store = event_store
        self.metric_store = metric_store
        self.safety = safety
        self.criterion = nn.CrossEntropyLoss(reduction="mean")

    @torch.inference_mode()
    def evaluate(
        self,
        loader: DataLoader[Any],
        *,
        task_id: str,
        split: str,
        global_step: int,
        epoch: int,
        trained_through_task: str | None = None,
    ) -> EvaluationResult:
        was_training = self.organism.training
        self.organism.eval()
        accumulator = ClassificationAccumulator(self.num_classes)
        started = time.perf_counter()
        cuda_start = None
        cuda_end = None
        if self.device.type == "cuda":
            cuda_start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            cuda_end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            cuda_start.record()
        for observations, targets in loader:
            observations = observations.to(self.device)
            targets = targets.to(self.device)
            logits: Tensor = self.organism(observations)
            loss = self.criterion(logits, targets)
            accumulator.update(logits, targets, mean_loss=float(loss))
        elapsed = time.perf_counter() - started
        gpu_elapsed = 0.0
        if cuda_start is not None and cuda_end is not None:
            cuda_end.record()
            cuda_end.synchronize()
            gpu_elapsed = float(cuda_start.elapsed_time(cuda_end)) / 1000.0
        if was_training:
            self.organism.train()
        self.organism.measure_device_memory()
        resources = self.organism.resources
        resources.wall_time_seconds += elapsed
        resources.gpu_time_seconds += gpu_elapsed
        resources.samples_processed += accumulator.sample_count
        resources.estimated_flops += (
            self.organism.forward_flops_per_sample * accumulator.sample_count
        )
        if self.safety is not None:
            self.safety.validate_usage(resources)
        metrics = accumulator.compute()
        result = EvaluationResult(
            task_id=task_id,
            split=split,
            metrics=metrics,
            samples=accumulator.sample_count,
            wall_time_seconds=elapsed,
        )
        self._record(result, global_step, epoch, trained_through_task)
        return result

    def _record(
        self,
        result: EvaluationResult,
        global_step: int,
        epoch: int,
        trained_through_task: str | None,
    ) -> None:
        resources = self.organism.resources
        if self.metric_store is not None:
            for metric_name, metric_value in result.metrics.items():
                self.metric_store.append(
                    MetricRecord(
                        run_id=self.run_id,
                        global_step=global_step,
                        epoch=epoch,
                        task_id=result.task_id,
                        trained_through_task=trained_through_task,
                        split=result.split,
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
                            result.samples, result.wall_time_seconds
                        ),
                    )
                )
        if self.event_store is not None:
            self.event_store.append(
                Event(
                    run_id=self.run_id,
                    event_type=EventType.EVALUATION_COMPLETED,
                    scope_type=ScopeType.TASK,
                    scope_id=result.task_id,
                    task_id=result.task_id,
                    global_step=global_step,
                    payload={
                        "split": result.split,
                        "trained_through_task": trained_through_task,
                        "metrics": result.metrics,
                        "samples": result.samples,
                        "wall_time_seconds": result.wall_time_seconds,
                    },
                )
            )
