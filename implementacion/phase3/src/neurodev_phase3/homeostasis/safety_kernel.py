"""Límites absolutos, deterministas e independientes de la homeostasis temporal."""

from __future__ import annotations

from dataclasses import dataclass

from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState


@dataclass(frozen=True, slots=True)
class IndividualSafetyKernel:
    """Última barrera antes del motor transaccional de Phase 2."""

    hard_parameter_cap: int = 1_500_000
    maximum_width_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.hard_parameter_cap <= 0:
            raise ValueError("hard parameter cap must be positive")
        if not 0 < self.maximum_width_fraction <= 0.25:
            raise ValueError("hard mutation magnitude cannot exceed 25%")

    def filter(
        self,
        decision: DevelopmentDecision,
        lifecycle: LifecycleRegistry,
        *,
        current_width: int | None = None,
        estimated_parameters_after: int | None = None,
    ) -> DevelopmentDecision:
        action = decision.selected_action
        if action is DevelopmentAction.NOOP:
            return decision
        if (
            estimated_parameters_after is not None
            and estimated_parameters_after > self.hard_parameter_cap
        ):
            return decision.safety_masked("HARD_PARAMETER_CAP")
        if action in {
            DevelopmentAction.MARK_DORMANT,
            DevelopmentAction.REACTIVATE,
            DevelopmentAction.PRUNE_COMPACT,
        }:
            target = decision.target_module_id
            if target is None or target not in lifecycle.modules:
                return decision.safety_masked("INVALID_TARGET")
            module = lifecycle.modules[target]
            state = ModuleLifecycleState(module.lifecycle_state)
            if action in {
                DevelopmentAction.MARK_DORMANT,
                DevelopmentAction.PRUNE_COMPACT,
            }:
                if module.protected:
                    return decision.safety_masked("PROTECTED_MODULE")
                if state is ModuleLifecycleState.IMMATURE:
                    return decision.safety_masked("IMMATURE_MODULE")
            if action is DevelopmentAction.PRUNE_COMPACT:
                if state is not ModuleLifecycleState.DORMANT:
                    return decision.safety_masked("COMPACTION_REQUIRES_DORMANCY")
            elif action is DevelopmentAction.MARK_DORMANT:
                if state is not ModuleLifecycleState.MATURE:
                    return decision.safety_masked("DORMANCY_REQUIRES_MATURITY")
            elif state is not ModuleLifecycleState.DORMANT:
                return decision.safety_masked("REACTIVATION_REQUIRES_DORMANCY")
        if action is DevelopmentAction.WIDEN and current_width is not None:
            maximum = max(1, int(current_width * self.maximum_width_fraction))
            if decision.action_magnitude > maximum:
                return decision.safety_masked("HARD_MAGNITUDE_LIMIT")
        return decision
