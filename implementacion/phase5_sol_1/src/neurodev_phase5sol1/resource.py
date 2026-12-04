"""Auditable resource accounting for structural-development experiments.

The ledger deliberately separates resident capacity, executed work and search overhead.
Accuracy cannot compensate for a budget breach: :class:`ResourceBudget` is a hard gate.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Final


class ResourceKind(StrEnum):
    TASK_FORWARD_MAC = "task_forward_mac"
    TASK_BACKWARD_MAC = "task_backward_mac"
    CONTROLLER_FORWARD_MAC = "controller_forward_mac"
    CONTROLLER_BACKWARD_MAC = "controller_backward_mac"
    SHADOW_PROBE_MAC = "shadow_probe_mac"
    PARAMETER_STEP = "parameter_step"
    ENVIRONMENT_INTERACTION = "environment_interaction"
    STRUCTURAL_ACTION = "structural_action"


_ZERO_HASH: Final = "0" * 64


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class ResourceEvent:
    index: int
    kind: ResourceKind
    amount: float
    stage: str
    condition: str
    previous_hash: str
    event_hash: str

    @classmethod
    def create(
        cls,
        *,
        index: int,
        kind: ResourceKind,
        amount: float,
        stage: str,
        condition: str,
        previous_hash: str,
    ) -> ResourceEvent:
        if index < 0:
            raise ValueError("event index must be non-negative")
        if not math.isfinite(amount) or amount < 0.0:
            raise ValueError("resource amount must be finite and non-negative")
        if not stage or not condition:
            raise ValueError("stage and condition are required")
        payload = {
            "index": index,
            "kind": kind.value,
            "amount": amount,
            "stage": stage,
            "condition": condition,
            "previous_hash": previous_hash,
        }
        event_hash = hashlib.sha256(_canonical_json(payload).encode()).hexdigest()
        return cls(
            index=index,
            kind=kind,
            amount=amount,
            stage=stage,
            condition=condition,
            previous_hash=previous_hash,
            event_hash=event_hash,
        )


@dataclass(frozen=True, slots=True)
class ResourceBudget:
    maximum_resident_parameters: int
    maximum_active_parameters: int
    maximum_training_macs: float
    maximum_search_macs: float
    maximum_environment_interactions: int
    maximum_structural_actions: int

    def __post_init__(self) -> None:
        numeric = asdict(self)
        if any(not math.isfinite(float(value)) or value < 0 for value in numeric.values()):
            raise ValueError("resource budget values must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    resident_parameters: int
    active_parameters_peak: int
    task_forward_macs: float
    task_backward_macs: float
    controller_forward_macs: float
    controller_backward_macs: float
    shadow_probe_macs: float
    parameter_steps: float
    environment_interactions: int
    structural_actions: int
    wall_seconds: float
    gpu_seconds: float
    peak_vram_bytes: int
    event_count: int
    chain_head: str

    @property
    def training_macs(self) -> float:
        return self.task_forward_macs + self.task_backward_macs

    @property
    def search_macs(self) -> float:
        return (
            self.controller_forward_macs
            + self.controller_backward_macs
            + self.shadow_probe_macs
        )

    def to_dict(self) -> dict[str, int | float | str]:
        payload: dict[str, int | float | str] = asdict(self)
        payload["training_macs"] = self.training_macs
        payload["search_macs"] = self.search_macs
        return payload


class ResourceLedger:
    """Append-only, hash-chained ledger with explicit capacity and runtime metrics."""

    def __init__(self, resident_parameters: int) -> None:
        if resident_parameters < 0:
            raise ValueError("resident_parameters must be non-negative")
        self.resident_parameters = resident_parameters
        self.active_parameters_peak = 0
        self.wall_seconds = 0.0
        self.gpu_seconds = 0.0
        self.peak_vram_bytes = 0
        self._events: list[ResourceEvent] = []

    @property
    def events(self) -> tuple[ResourceEvent, ...]:
        return tuple(self._events)

    def observe_active_parameters(self, value: int) -> None:
        if value < 0 or value > self.resident_parameters:
            raise ValueError("active parameters must be inside resident capacity")
        self.active_parameters_peak = max(self.active_parameters_peak, value)

    def observe_runtime(
        self, *, wall_seconds: float, gpu_seconds: float, peak_vram_bytes: int
    ) -> None:
        if (
            not math.isfinite(wall_seconds)
            or not math.isfinite(gpu_seconds)
            or wall_seconds < 0.0
            or gpu_seconds < 0.0
            or peak_vram_bytes < 0
        ):
            raise ValueError("runtime measurements must be finite and non-negative")
        self.wall_seconds += wall_seconds
        self.gpu_seconds += gpu_seconds
        self.peak_vram_bytes = max(self.peak_vram_bytes, peak_vram_bytes)

    def record(
        self,
        kind: ResourceKind,
        amount: float,
        *,
        stage: str,
        condition: str,
    ) -> ResourceEvent:
        event = ResourceEvent.create(
            index=len(self._events),
            kind=kind,
            amount=amount,
            stage=stage,
            condition=condition,
            previous_hash=self._events[-1].event_hash if self._events else _ZERO_HASH,
        )
        self._events.append(event)
        return event

    def snapshot(self) -> ResourceSnapshot:
        sums = {kind: 0.0 for kind in ResourceKind}
        for event in self._events:
            sums[event.kind] += event.amount
        return ResourceSnapshot(
            resident_parameters=self.resident_parameters,
            active_parameters_peak=self.active_parameters_peak,
            task_forward_macs=sums[ResourceKind.TASK_FORWARD_MAC],
            task_backward_macs=sums[ResourceKind.TASK_BACKWARD_MAC],
            controller_forward_macs=sums[ResourceKind.CONTROLLER_FORWARD_MAC],
            controller_backward_macs=sums[ResourceKind.CONTROLLER_BACKWARD_MAC],
            shadow_probe_macs=sums[ResourceKind.SHADOW_PROBE_MAC],
            parameter_steps=sums[ResourceKind.PARAMETER_STEP],
            environment_interactions=int(sums[ResourceKind.ENVIRONMENT_INTERACTION]),
            structural_actions=int(sums[ResourceKind.STRUCTURAL_ACTION]),
            wall_seconds=self.wall_seconds,
            gpu_seconds=self.gpu_seconds,
            peak_vram_bytes=self.peak_vram_bytes,
            event_count=len(self._events),
            chain_head=self._events[-1].event_hash if self._events else _ZERO_HASH,
        )

    def validate_chain(self) -> None:
        previous = _ZERO_HASH
        for expected_index, event in enumerate(self._events):
            rebuilt = ResourceEvent.create(
                index=expected_index,
                kind=event.kind,
                amount=event.amount,
                stage=event.stage,
                condition=event.condition,
                previous_hash=previous,
            )
            if rebuilt != event:
                raise ValueError(f"resource ledger corruption at event {expected_index}")
            previous = event.event_hash

    def breaches(self, budget: ResourceBudget) -> tuple[str, ...]:
        state = self.snapshot()
        failures: list[str] = []
        if state.resident_parameters > budget.maximum_resident_parameters:
            failures.append("RESIDENT_PARAMETERS")
        if state.active_parameters_peak > budget.maximum_active_parameters:
            failures.append("ACTIVE_PARAMETERS")
        if state.training_macs > budget.maximum_training_macs:
            failures.append("TRAINING_MACS")
        if state.search_macs > budget.maximum_search_macs:
            failures.append("SEARCH_MACS")
        if state.environment_interactions > budget.maximum_environment_interactions:
            failures.append("ENVIRONMENT_INTERACTIONS")
        if state.structural_actions > budget.maximum_structural_actions:
            failures.append("STRUCTURAL_ACTIONS")
        return tuple(failures)
