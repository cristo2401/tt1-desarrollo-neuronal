"""Homeostasis masks unstable decisions without replacing the hard Safety Kernel."""

from __future__ import annotations

from dataclasses import dataclass, field

from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.homeostasis.hysteresis import HysteresisLatch, PersistenceTracker
from neurodev_phase3.homeostasis.scores import (
    GrowthWeights,
    PruneWeights,
    growth_pressure,
    prune_pressure,
)
from neurodev_phase3.organism.diagnostics import DiagnosticSnapshot
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState


@dataclass(slots=True)
class HomeostaticState:
    last_structural_step: int | None = None
    extended_cooldown_until: int = 0
    actions_per_task: dict[str, int] = field(default_factory=dict)
    last_action_by_module: dict[str, str] = field(default_factory=dict)


class HomeostasisManager:
    def __init__(
        self,
        constraints: HomeostasisConstraints | None = None,
        growth_weights: GrowthWeights | None = None,
        prune_weights: PruneWeights | None = None,
    ) -> None:
        self.constraints = constraints or HomeostasisConstraints()
        self.growth_weights = growth_weights or GrowthWeights()
        self.prune_weights = prune_weights or PruneWeights()
        self.state = HomeostaticState()
        self.persistence = PersistenceTracker(self.constraints.persistence_windows)
        self.growth_latch = HysteresisLatch(
            self.constraints.grow_on_threshold,
            self.constraints.grow_off_threshold,
        )

    def filter(
        self,
        decision: DevelopmentDecision,
        diagnostics: DiagnosticSnapshot,
        lifecycle: LifecycleRegistry,
        *,
        current_width: int | None = None,
        estimated_parameters_after: int | None = None,
    ) -> DevelopmentDecision:
        action = decision.proposed_action
        if action is DevelopmentAction.NOOP:
            return decision
        step = decision.global_step
        target = decision.target_module_id
        if action is not DevelopmentAction.REACTIVATE and self._cooldown_active(step):
            return decision.masked("STRUCTURAL_COOLDOWN")
        task_key = decision.task_id or "__NO_TASK__"
        action_count = self.state.actions_per_task.get(task_key, 0)
        if action_count >= self.constraints.maximum_actions_per_task:
            return decision.masked("TASK_ACTION_LIMIT")
        if action in {DevelopmentAction.WIDEN, DevelopmentAction.ADD_BLOCK}:
            pressure = growth_pressure(diagnostics.global_state, self.growth_weights)
            latched = self.growth_latch.update(pressure)
            persistent = self.persistence.observe("growth", latched)
            if not persistent:
                return decision.masked("GROWTH_NOT_PERSISTENT")
            if estimated_parameters_after is not None:
                target_cap = int(
                    self.constraints.hard_parameter_cap * self.constraints.budget_target_fraction
                )
                if estimated_parameters_after > target_cap:
                    return decision.masked("BUDGET_RESERVE")
            if action is DevelopmentAction.WIDEN and current_width is not None:
                maximum = max(1, int(current_width * self.constraints.maximum_width_fraction))
                if decision.action_magnitude > maximum:
                    decision = decision.with_magnitude(maximum, "MAGNITUDE_CLAMPED")
        elif action is DevelopmentAction.MARK_DORMANT:
            if target is None:
                return decision.masked("MISSING_TARGET")
            module = lifecycle.modules[target]
            if module.protected:
                return decision.masked("PROTECTED_MODULE")
            if ModuleLifecycleState(module.lifecycle_state) is not ModuleLifecycleState.MATURE:
                return decision.masked("MODULE_NOT_MATURE")
            score = prune_pressure(
                diagnostics.module(target),
                diagnostics.global_state.budget_pressure,
                self.prune_weights,
            )
            persistent = self.persistence.observe(
                f"prune:{target}", score >= self.constraints.prune_threshold
            )
            if not persistent:
                return decision.masked("PRUNE_NOT_PERSISTENT")
        elif action is DevelopmentAction.PRUNE_COMPACT:
            if target is None:
                return decision.masked("MISSING_TARGET")
            module = lifecycle.modules[target]
            if module.protected:
                return decision.masked("PROTECTED_MODULE")
            if ModuleLifecycleState(module.lifecycle_state) is not ModuleLifecycleState.DORMANT:
                return decision.masked("MODULE_NOT_DORMANT")
            dormant_since = module.dormant_since_step
            observation_steps = self.constraints.dormant_observation_steps
            if dormant_since is None or step - dormant_since < observation_steps:
                return decision.masked("DORMANT_OBSERVATION_PENDING")
        elif action is DevelopmentAction.REACTIVATE:
            if target is None:
                return decision.masked("MISSING_TARGET")
            target_state = ModuleLifecycleState(lifecycle.modules[target].lifecycle_state)
            if target_state is not ModuleLifecycleState.DORMANT:
                return decision.masked("MODULE_NOT_DORMANT")
        return decision

    def record_execution(self, decision: DevelopmentDecision) -> None:
        if decision.selected_action is DevelopmentAction.NOOP:
            return
        self.state.last_structural_step = decision.global_step
        task_key = decision.task_id or "__NO_TASK__"
        current_count = self.state.actions_per_task.get(task_key, 0)
        self.state.actions_per_task[task_key] = current_count + 1
        if decision.target_module_id is not None:
            self.state.last_action_by_module[decision.target_module_id] = (
                decision.selected_action.value
            )

    def record_rollback(self, global_step: int) -> None:
        self.state.extended_cooldown_until = global_step + (
            self.constraints.structural_cooldown * self.constraints.rollback_cooldown_multiplier
        )

    def _cooldown_active(self, global_step: int) -> bool:
        if global_step < self.state.extended_cooldown_until:
            return True
        if self.state.last_structural_step is None:
            return False
        return global_step - self.state.last_structural_step < self.constraints.structural_cooldown
