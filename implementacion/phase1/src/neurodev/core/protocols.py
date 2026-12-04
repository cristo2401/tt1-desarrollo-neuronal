"""Interfaces mínimas compartibles por organismos y colectivos futuros."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from torch import Tensor

from neurodev.core.budget import ResourceUsage
from neurodev.core.specs import ArchitectureSpec


@dataclass(frozen=True, slots=True)
class SystemOutput:
    logits: Tensor
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SystemSnapshot:
    architecture: ArchitectureSpec
    architecture_hash: str
    resources: ResourceUsage
    global_step: int


class PredictiveSystem(Protocol):
    @property
    def architecture_spec(self) -> ArchitectureSpec: ...

    def predict(self, observations: Tensor) -> SystemOutput: ...

    def snapshot(self) -> SystemSnapshot: ...

