"""Estado y resultado de una transacción estructural."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from neurodev_phase2.development.actions import RollbackReason, TransactionState
from neurodev_phase2.development.identity import ArchitectureSnapshot
from neurodev_phase2.development.mappings import ParameterMapping
from neurodev_phase2.development.validation import ShadowValidationReport
from neurodev_phase2.morphisms.base import WidenRecord


@dataclass(frozen=True, slots=True)
class MutationExecutionContext:
    """Declaración verificable del límite seguro donde puede comenzar una mutación."""

    optimizer_step_completed: bool = True
    forward_in_progress: bool = False
    autograd_graph_pending: bool = False
    gradients_cleared: bool = True
    checkpoint_available: bool = True

    @property
    def is_safe(self) -> bool:
        return (
            self.optimizer_step_completed
            and not self.forward_in_progress
            and not self.autograd_graph_pending
            and self.gradients_cleared
            and self.checkpoint_available
        )


@dataclass(slots=True)
class OrganismState:
    model: nn.Module
    optimizer: torch.optim.AdamW
    architecture: ArchitectureSnapshot
    global_step: int = 0
    trainer_counters: dict[str, int | float] = field(default_factory=dict)
    scheduler_state: dict[str, Any] | None = None
    amp_scaler_state: dict[str, Any] | None = None
    widen_records: dict[str, WidenRecord] = field(default_factory=dict)

    def clone_auxiliary_state(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        return deepcopy(self.scheduler_state), deepcopy(self.amp_scaler_state)


@dataclass(frozen=True, slots=True)
class MutationResult:
    mutation_id: str
    state: TransactionState
    committed: bool
    reason: RollbackReason | None
    mapping: ParameterMapping | None
    shadow_report: ShadowValidationReport | None
    architecture_hash_before: str
    architecture_hash_after: str
    params_before: int
    params_after: int
