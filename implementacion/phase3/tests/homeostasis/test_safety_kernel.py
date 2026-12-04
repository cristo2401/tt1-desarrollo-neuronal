from __future__ import annotations

from conftest import registry_with_module

from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.homeostasis.safety_kernel import IndividualSafetyKernel
from neurodev_phase3.organism.lifecycle import ModuleLifecycleState


def _decision(action: DevelopmentAction, magnitude: int = 0) -> DevelopmentDecision:
    return DevelopmentDecision(
        "safety-decision",
        1000,
        "task",
        action,
        action,
        "plastic-1",
        magnitude,
        (),
        ("CONTROLLED_TEST",),
    )


def test_safety_kernel_blocks_immature_pruning() -> None:
    lifecycle = registry_with_module(state=ModuleLifecycleState.IMMATURE)
    result = IndividualSafetyKernel().filter(_decision(DevelopmentAction.PRUNE_COMPACT), lifecycle)
    assert result.selected_action is DevelopmentAction.NOOP
    assert result.safety_reason == "IMMATURE_MODULE"


def test_safety_kernel_blocks_hard_budget_violation() -> None:
    lifecycle = registry_with_module(state=ModuleLifecycleState.MATURE)
    result = IndividualSafetyKernel().filter(
        _decision(DevelopmentAction.WIDEN, 8),
        lifecycle,
        current_width=128,
        estimated_parameters_after=1_500_001,
    )
    assert result.selected_action is DevelopmentAction.NOOP
    assert result.safety_reason == "HARD_PARAMETER_CAP"


def test_safety_kernel_blocks_oversized_widen() -> None:
    lifecycle = registry_with_module(state=ModuleLifecycleState.MATURE)
    result = IndividualSafetyKernel().filter(
        _decision(DevelopmentAction.WIDEN, 33),
        lifecycle,
        current_width=128,
    )
    assert result.selected_action is DevelopmentAction.NOOP
    assert result.safety_reason == "HARD_MAGNITUDE_LIMIT"
