"""Contratos comunes para routing batch-level."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor


class RoutingMode(StrEnum):
    ALL_ACTIVE = "ALL_ACTIVE"
    SOFT = "SOFT"
    HARD = "HARD"


class RoutingCondition(StrEnum):
    TASK_ORACLE = "ROUTE_TASK_ORACLE"
    BOUNDARY_ONLY = "ROUTE_BOUNDARY_ONLY"
    CONTEXTUAL = "ROUTE_CONTEXTUAL"


@dataclass(frozen=True, slots=True)
class RoutingContext:
    novelty: float
    uncertainty: float
    recent_loss: float
    memory_state: float
    budget_pressure: float
    boundary_detected: bool = False
    task_id_for_analysis_only: str | None = None


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    mode: RoutingMode
    selected_indices: tuple[int, ...]
    probabilities: Tensor
    mask: Tensor
    task_id_given_to_router: bool
    flops_all: int
    flops_active: int
    params_total: int
    params_active: int


def context_features(
    context: RoutingContext,
    condition: RoutingCondition,
    *,
    device: torch.device | None = None,
) -> Tensor:
    values = [
        context.novelty,
        context.uncertainty,
        context.recent_loss,
        context.memory_state,
        context.budget_pressure,
    ]
    if condition is RoutingCondition.BOUNDARY_ONLY:
        values.append(float(context.boundary_detected))
    elif condition is RoutingCondition.TASK_ORACLE:
        if context.task_id_for_analysis_only is None:
            raise ValueError("oracle routing requires a task ID")
        stable_code = sum(context.task_id_for_analysis_only.encode("utf-8")) % 997
        values.append(stable_code / 997)
    return torch.tensor(values, dtype=torch.float32, device=device)
