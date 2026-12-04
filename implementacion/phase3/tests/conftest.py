from __future__ import annotations

from neurodev_phase3.organism.diagnostics import (
    ActivationStatistics,
    DiagnosticSnapshot,
    GlobalDiagnostic,
    GradientStatistics,
    ModuleCost,
    ModuleDiagnostic,
)
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState


def make_module_diagnostic(
    module_id: str = "plastic-1",
    *,
    state: ModuleLifecycleState = ModuleLifecycleState.MATURE,
    usage: float = 0.8,
    redundancy: float = 0.1,
    importance: float = 0.2,
    saturation: float = 0.1,
    protected: bool = False,
    windows: int = 3,
) -> ModuleDiagnostic:
    return ModuleDiagnostic(
        module_id=module_id,
        age=800,
        lifecycle_state=state.value,
        activation=ActivationStatistics(0.0, 1.0, 2.0, 0.1, saturation, 0.0, usage),
        gradient=GradientStatistics(0.1, 0.01, 0.01, 0.0, 0, True),
        redundancy=redundancy,
        interventional_importance=importance,
        cost=ModuleCost(100, 100, 200, 400),
        protected=protected,
        diagnostic_windows=windows,
    )


def make_snapshot(
    *,
    step: int = 1000,
    task_id: str = "task-1",
    modules: tuple[ModuleDiagnostic, ...] | None = None,
    plateau: float = 0.0,
    overfit: float = 0.0,
    novelty: float = 0.0,
    interference: float = 0.0,
    forgetting: float = 0.0,
    saturation: float = 0.0,
    budget: float = 0.2,
    recent_actions: tuple[str, ...] = (),
) -> DiagnosticSnapshot:
    return DiagnosticSnapshot(
        GlobalDiagnostic(
            global_step=step,
            task_id=task_id,
            train_loss=1.0,
            validation_loss=1.1,
            loss_slope=0.0,
            plateau=plateau,
            overfit=overfit,
            novelty=novelty,
            interference=interference,
            forgetting=forgetting,
            saturation=saturation,
            budget_pressure=budget,
            recent_actions=recent_actions,
        ),
        modules if modules is not None else (make_module_diagnostic(),),
    )


def registry_with_module(
    *,
    state: ModuleLifecycleState = ModuleLifecycleState.MATURE,
    protected: bool = False,
    birth_step: int = 0,
) -> LifecycleRegistry:
    registry = LifecycleRegistry()
    module = registry.birth(
        module_id="plastic-1",
        module_type="WIDEN_COHORT",
        parent_module_ids=("hidden",),
        birth_mutation_id="mutation-1",
        birth_step=birth_step,
        unit_ids=("unit-1",),
        parameter_ids=("hidden.weight",),
        protected=protected,
    )
    module.diagnostic_windows = 3
    mature_or_later = {
        ModuleLifecycleState.MATURE,
        ModuleLifecycleState.DORMANT,
        ModuleLifecycleState.DEAD,
    }
    if state in mature_or_later:
        registry.transition("plastic-1", ModuleLifecycleState.MATURE, 500, ("TEST",))
    if state in {ModuleLifecycleState.DORMANT, ModuleLifecycleState.DEAD}:
        registry.mark_dormant("plastic-1", 700, ("TEST",))
    if state is ModuleLifecycleState.DEAD:
        registry.mark_dead("plastic-1", 1300, ("TEST",))
    return registry
