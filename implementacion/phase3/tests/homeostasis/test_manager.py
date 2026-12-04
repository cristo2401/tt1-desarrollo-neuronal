from __future__ import annotations

from conftest import make_module_diagnostic, make_snapshot, registry_with_module

from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.organism.lifecycle import ModuleLifecycleState


def _decision(
    action: DevelopmentAction,
    *,
    step: int = 1000,
    target: str | None = "plastic-1",
    magnitude: int = 16,
) -> DevelopmentDecision:
    return DevelopmentDecision(
        f"d-{step}-{action.value}",
        step,
        "task-1",
        action,
        action,
        target,
        magnitude,
        (),
        ("TEST",),
    )


def _high_growth_snapshot(step: int = 1000):  # type: ignore[no-untyped-def]
    return make_snapshot(
        step=step,
        plateau=1.0,
        novelty=1.0,
        interference=1.0,
        saturation=1.0,
        budget=0.0,
    )


def test_persistence_rejects_single_spike() -> None:
    manager = HomeostasisManager()
    registry = registry_with_module()
    decision = _decision(DevelopmentAction.WIDEN)
    first = manager.filter(decision, _high_growth_snapshot(), registry, current_width=128)
    second = manager.filter(decision, _high_growth_snapshot(), registry, current_width=128)
    third = manager.filter(decision, _high_growth_snapshot(), registry, current_width=128)
    assert first.selected_action is DevelopmentAction.NOOP
    assert second.selected_action is DevelopmentAction.NOOP
    assert third.selected_action is DevelopmentAction.WIDEN


def test_cooldown_blocks_rapid_mutation() -> None:
    manager = HomeostasisManager()
    registry = registry_with_module()
    manager.record_execution(_decision(DevelopmentAction.WIDEN, step=900))
    filtered = manager.filter(
        _decision(DevelopmentAction.ADD_BLOCK, step=1000),
        _high_growth_snapshot(),
        registry,
    )
    assert filtered.homeostasis_reason == "STRUCTURAL_COOLDOWN"


def test_homeostasis_respects_budget_reserve() -> None:
    manager = HomeostasisManager()
    registry = registry_with_module()
    decision = _decision(DevelopmentAction.WIDEN)
    for _ in range(2):
        manager.filter(decision, _high_growth_snapshot(), registry)
    filtered = manager.filter(
        decision,
        _high_growth_snapshot(),
        registry,
        estimated_parameters_after=1_400_000,
    )
    assert filtered.homeostasis_reason == "BUDGET_RESERVE"


def test_growth_magnitude_is_clamped_to_quarter_width() -> None:
    manager = HomeostasisManager()
    registry = registry_with_module()
    decision = _decision(DevelopmentAction.WIDEN, magnitude=50)
    for _ in range(2):
        manager.filter(decision, _high_growth_snapshot(), registry, current_width=100)
    filtered = manager.filter(decision, _high_growth_snapshot(), registry, current_width=100)
    assert filtered.selected_action is DevelopmentAction.WIDEN
    assert filtered.action_magnitude == 25


def test_immature_and_protected_modules_cannot_be_dormant() -> None:
    immature = registry_with_module(state=ModuleLifecycleState.IMMATURE)
    module = make_module_diagnostic(state=ModuleLifecycleState.IMMATURE)
    manager = HomeostasisManager()
    filtered = manager.filter(
        _decision(DevelopmentAction.MARK_DORMANT),
        make_snapshot(modules=(module,)),
        immature,
    )
    assert filtered.homeostasis_reason == "MODULE_NOT_MATURE"
    protected = registry_with_module(protected=True)
    protected_module = make_module_diagnostic(protected=True)
    filtered = manager.filter(
        _decision(DevelopmentAction.MARK_DORMANT),
        make_snapshot(modules=(protected_module,)),
        protected,
    )
    assert filtered.homeostasis_reason == "PROTECTED_MODULE"


def test_destructive_dormancy_reactivates_module() -> None:
    manager = HomeostasisManager()
    registry = registry_with_module(state=ModuleLifecycleState.DORMANT)
    manager.record_execution(_decision(DevelopmentAction.WIDEN, step=900))
    filtered = manager.filter(
        _decision(DevelopmentAction.REACTIVATE, step=1000),
        make_snapshot(
            modules=(make_module_diagnostic(state=ModuleLifecycleState.DORMANT, importance=0.5),)
        ),
        registry,
    )
    assert filtered.selected_action is DevelopmentAction.REACTIVATE


def test_dormant_compaction_waits_for_observation_period() -> None:
    manager = HomeostasisManager()
    registry = registry_with_module(state=ModuleLifecycleState.DORMANT)
    decision = _decision(DevelopmentAction.PRUNE_COMPACT, step=1000)
    pending = manager.filter(decision, make_snapshot(), registry)
    assert pending.homeostasis_reason == "DORMANT_OBSERVATION_PENDING"
    accepted = manager.filter(
        _decision(DevelopmentAction.PRUNE_COMPACT, step=1300),
        make_snapshot(step=1300),
        registry,
    )
    assert accepted.selected_action is DevelopmentAction.PRUNE_COMPACT
