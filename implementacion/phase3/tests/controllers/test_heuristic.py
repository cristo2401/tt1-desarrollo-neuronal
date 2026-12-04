from __future__ import annotations

from conftest import make_module_diagnostic, make_snapshot, registry_with_module

from neurodev_phase3.controllers.actions import DevelopmentAction
from neurodev_phase3.controllers.development_heuristic import HeuristicDevelopmentController
from neurodev_phase3.organism.lifecycle import ModuleLifecycleState


def test_controller_grows_under_capacity_pressure_and_explains_target() -> None:
    controller = HeuristicDevelopmentController()
    decision = controller.decide(
        make_snapshot(
            plateau=1.0,
            novelty=1.0,
            interference=1.0,
            saturation=1.0,
            budget=0.0,
        ),
        registry_with_module(),
    )
    assert decision.proposed_action is DevelopmentAction.WIDEN
    assert decision.target_module_id == "plastic-1"
    assert decision.candidate_ranking
    assert "PERSISTENT_CAPACITY_PRESSURE" in decision.reason_codes


def test_controller_distinguishes_overfit_from_underfit() -> None:
    decision = HeuristicDevelopmentController().decide(
        make_snapshot(
            plateau=1.0,
            novelty=1.0,
            interference=1.0,
            saturation=1.0,
            overfit=1.0,
            budget=0.0,
        ),
        registry_with_module(),
    )
    assert decision.proposed_action is not DevelopmentAction.WIDEN


def test_controller_marks_multisignal_prune_candidate_dormant() -> None:
    module = make_module_diagnostic(usage=0.0, redundancy=1.0, importance=0.0)
    decision = HeuristicDevelopmentController().decide(
        make_snapshot(modules=(module,), budget=0.8),
        registry_with_module(),
    )
    assert decision.proposed_action is DevelopmentAction.MARK_DORMANT
    assert decision.target_module_id == "plastic-1"


def test_controller_reactivates_damaging_dormancy_first() -> None:
    module = make_module_diagnostic(state=ModuleLifecycleState.DORMANT, importance=0.5)
    decision = HeuristicDevelopmentController().decide(
        make_snapshot(modules=(module,)),
        registry_with_module(state=ModuleLifecycleState.DORMANT),
    )
    assert decision.proposed_action is DevelopmentAction.REACTIVATE


def test_controller_is_deterministic_and_checkpointable() -> None:
    snapshot = make_snapshot()
    lifecycle = registry_with_module()
    first = HeuristicDevelopmentController()
    first.decide(snapshot, lifecycle)
    restored = HeuristicDevelopmentController()
    restored.load_state_dict(first.state_dict())
    assert first.decide(snapshot, lifecycle) == restored.decide(snapshot, lifecycle)
