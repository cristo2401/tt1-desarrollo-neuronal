"""Acciones estructurales lentas y auditables de Phase 5."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from neurodev_phase5.modules.primitives import ModuleKind


class TypedDevelopmentAction(StrEnum):
    NOOP = "NOOP"
    WIDEN = "WIDEN"
    ADD_TYPED_MODULE = "ADD_TYPED_MODULE"
    ADD_BRANCH = "ADD_BRANCH"
    ADD_ROUTER = "ADD_ROUTER"
    ADD_FUSION = "ADD_FUSION"
    FREEZE_MODULE = "FREEZE_MODULE"
    UNFREEZE_MODULE = "UNFREEZE_MODULE"
    MARK_DORMANT = "MARK_DORMANT"
    REACTIVATE = "REACTIVATE"
    PRUNE_BRANCH = "PRUNE_BRANCH"


@dataclass(frozen=True, slots=True)
class TypedActionProposal:
    action: TypedDevelopmentAction
    target_id: str | None
    module_kind: ModuleKind | None
    size: int
    reason_codes: tuple[str, ...]
    expected_parameters_after: int

    def feasible(self, hard_parameter_cap: int = 1_500_000) -> bool:
        return 0 <= self.expected_parameters_after <= hard_parameter_cap
