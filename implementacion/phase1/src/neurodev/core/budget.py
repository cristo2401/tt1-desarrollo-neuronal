"""Presupuestos externos y consumo mutable del sistema."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from neurodev.core.specs import StructuralAction


class BudgetViolation(RuntimeError):
    """Raised before an operation can exceed the immutable experiment budget."""


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    max_parameters: int
    max_vram_bytes: int
    max_gpu_seconds: float
    max_wall_seconds: float
    max_steps: int
    allowed_structural_actions: frozenset[StructuralAction] = frozenset(
        {StructuralAction.NOOP}
    )

    def __post_init__(self) -> None:
        numeric = (
            self.max_parameters,
            self.max_vram_bytes,
            self.max_gpu_seconds,
            self.max_wall_seconds,
            self.max_steps,
        )
        if any(value <= 0 for value in numeric):
            raise ValueError("all resource limits must be positive")
        if self.allowed_structural_actions != frozenset({StructuralAction.NOOP}):
            raise ValueError("Phase 1 only permits the NOOP structural action")


@dataclass(slots=True)
class ResourceUsage:
    params_total: int = 0
    params_active: int = 0
    estimated_flops: float = 0.0
    vram_current_bytes: int = 0
    vram_peak_bytes: int = 0
    gpu_time_seconds: float = 0.0
    wall_time_seconds: float = 0.0
    samples_processed: int = 0
    global_step: int = 0

    def __post_init__(self) -> None:
        if any(value < 0 for value in self.as_dict().values()):
            raise ValueError("resource usage cannot be negative")
        if self.params_active > self.params_total:
            raise ValueError("active parameters cannot exceed total parameters")

    def as_dict(self) -> dict[str, int | float]:
        return {
            "params_total": self.params_total,
            "params_active": self.params_active,
            "estimated_flops": self.estimated_flops,
            "vram_current_bytes": self.vram_current_bytes,
            "vram_peak_bytes": self.vram_peak_bytes,
            "gpu_time_seconds": self.gpu_time_seconds,
            "wall_time_seconds": self.wall_time_seconds,
            "samples_processed": self.samples_processed,
            "global_step": self.global_step,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ResourceUsage:
        return cls(
            params_total=int(payload["params_total"]),
            params_active=int(payload["params_active"]),
            estimated_flops=float(payload["estimated_flops"]),
            vram_current_bytes=int(payload["vram_current_bytes"]),
            vram_peak_bytes=int(payload["vram_peak_bytes"]),
            gpu_time_seconds=float(payload["gpu_time_seconds"]),
            wall_time_seconds=float(payload["wall_time_seconds"]),
            samples_processed=int(payload["samples_processed"]),
            global_step=int(payload["global_step"]),
        )
