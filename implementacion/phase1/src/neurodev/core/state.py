"""Estado mutable separado de las especificaciones inmutables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from neurodev.core.budget import ResourceUsage
from neurodev.core.specs import OrganismSpec


@dataclass(slots=True)
class TrainerState:
    global_step: int = 0
    epoch: int = 0
    batch_in_epoch: int = 0
    current_task: str | None = None
    best_metric: float | None = None
    stopped: bool = False

    def as_dict(self) -> dict[str, int | float | str | bool | None]:
        return {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "current_task": self.current_task,
            "best_metric": self.best_metric,
            "stopped": self.stopped,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainerState:
        return cls(
            global_step=int(payload["global_step"]),
            epoch=int(payload["epoch"]),
            batch_in_epoch=int(payload["batch_in_epoch"]),
            current_task=payload.get("current_task"),
            best_metric=payload.get("best_metric"),
            stopped=bool(payload.get("stopped", False)),
        )


@dataclass(slots=True)
class OrganismState:
    spec: OrganismSpec
    resources: ResourceUsage = field(default_factory=ResourceUsage)
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)
    memory: tuple[()] = ()

    def __post_init__(self) -> None:
        if self.memory:
            raise ValueError("Phase 1 organism memory must remain empty")

