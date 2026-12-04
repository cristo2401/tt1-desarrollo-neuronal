"""Kernel externo e inmutable para validar acciones, splits y recursos."""

from __future__ import annotations

from dataclasses import dataclass

from neurodev.core.budget import BudgetSpec, BudgetViolation, ResourceUsage
from neurodev.core.specs import ArchitectureSpec, StructuralAction


@dataclass(frozen=True, slots=True)
class SafetyKernel:
    budget: BudgetSpec
    allowed_training_splits: frozenset[str] = frozenset({"train"})
    sealed_splits: frozenset[str] = frozenset({"sealed_test"})
    final_metric: str = "accuracy"
    termination_reasons: frozenset[str] = frozenset(
        {"COMPLETED", "BUDGET_EXHAUSTED", "USER_STOP", "FAILURE"}
    )

    def validate_architecture(self, architecture: ArchitectureSpec, parameter_count: int) -> None:
        self.authorize_action(architecture.structural_action)
        if parameter_count > self.budget.max_parameters:
            raise BudgetViolation(
                f"architecture has {parameter_count} parameters; "
                f"budget permits {self.budget.max_parameters}"
            )

    def authorize_action(self, action: StructuralAction) -> None:
        if action not in self.budget.allowed_structural_actions:
            raise BudgetViolation(f"structural action {action} is not allowed")

    def authorize_training_split(self, split: str) -> None:
        if split in self.sealed_splits:
            raise BudgetViolation(f"sealed split {split!r} cannot be used for training")
        if split not in self.allowed_training_splits:
            raise BudgetViolation(f"training split {split!r} is not authorized")

    def validate_usage(self, usage: ResourceUsage) -> None:
        checks = (
            (usage.params_total, self.budget.max_parameters, "parameters"),
            (usage.vram_peak_bytes, self.budget.max_vram_bytes, "VRAM bytes"),
            (usage.gpu_time_seconds, self.budget.max_gpu_seconds, "GPU seconds"),
            (usage.wall_time_seconds, self.budget.max_wall_seconds, "wall seconds"),
            (usage.global_step, self.budget.max_steps, "steps"),
        )
        for current, limit, label in checks:
            if current > limit:
                raise BudgetViolation(f"{label} budget exceeded: {current} > {limit}")

    def authorize_termination(self, reason: str) -> None:
        if reason not in self.termination_reasons:
            raise BudgetViolation(f"termination reason {reason!r} is not authorized")

