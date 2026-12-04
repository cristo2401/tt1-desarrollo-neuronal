"""Esquemas densos separados de los eventos esporádicos."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import polars as pl

METRIC_SCHEMA = {
    "schema_version": pl.String,
    "run_id": pl.String,
    "global_step": pl.Int64,
    "epoch": pl.Int64,
    "task_id": pl.String,
    "trained_through_task": pl.String,
    "split": pl.String,
    "metric_name": pl.String,
    "metric_value": pl.Float64,
    "params_total": pl.Int64,
    "params_active": pl.Int64,
    "estimated_flops": pl.Float64,
    "vram_current_bytes": pl.Int64,
    "vram_peak_bytes": pl.Int64,
    "gpu_time_seconds": pl.Float64,
    "wall_time_seconds": pl.Float64,
    "samples_processed": pl.Int64,
    "throughput_samples_second": pl.Float64,
}


@dataclass(frozen=True, slots=True)
class MetricRecord:
    run_id: str
    global_step: int
    epoch: int
    task_id: str | None
    trained_through_task: str | None
    split: str
    metric_name: str
    metric_value: float
    params_total: int
    params_active: int
    estimated_flops: float
    vram_current_bytes: int
    vram_peak_bytes: int
    gpu_time_seconds: float
    wall_time_seconds: float
    samples_processed: int
    throughput_samples_second: float
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.global_step < 0 or self.epoch < 0:
            raise ValueError("metric coordinates cannot be negative")
        if not self.metric_name or not self.split:
            raise ValueError("metric name and split are required")
        if not math.isfinite(self.metric_value):
            raise ValueError("metric values must be finite")
        if self.params_active > self.params_total:
            raise ValueError("active parameters cannot exceed total parameters")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
