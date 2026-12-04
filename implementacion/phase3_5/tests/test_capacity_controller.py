from __future__ import annotations

import pytest

from neurodev_phase35.control.capacity_controller import (
    CapacityController,
    CapacityControllerConfig,
)
from neurodev_phase35.models.anatomy import ArchitectureSpec


def _controller() -> CapacityController:
    return CapacityController(
        CapacityControllerConfig(
            warmup_steps=100,
            cooldown_steps=200,
            persistence_windows=2,
            plateau_window=3,
            plateau_relative_improvement=0.01,
            underfit_target_accuracy=0.7,
            maximum_generalization_gap=0.2,
            minimum_rank_fraction=0.1,
            growth_pressure_threshold=0.5,
            minimum_post_growth_relative_gain=0.002,
            width_ladder=(16, 32, 64),
            maximum_residual_blocks=1,
            hard_parameter_cap=1_000_000,
        )
    )


def test_persistent_undercapacity_triggers_widen() -> None:
    controller = _controller()
    spec = ArchitectureSpec(100, 16, 3)
    decisions = []
    for step in (0, 100, 200, 300):
        decisions.append(
            controller.diagnose_and_decide(
                step=step,
                train_loss_ema=1.0,
                train_accuracy_ema=0.4,
                development_loss=1.0,
                development_accuracy=0.35,
                representation_rank=12.0,
                rank_fraction=0.75,
                current_spec=spec,
            )
        )
    assert decisions[-1].action == "WIDEN"
    assert decisions[-1].target_spec == ArchitectureSpec(100, 32, 3)


def test_growth_credit_and_cooldown_are_recorded() -> None:
    controller = _controller()
    spec = ArchitectureSpec(100, 16, 3)
    controller.record_growth(200, 1.0)
    decision = controller.diagnose_and_decide(
        step=300,
        train_loss_ema=0.9,
        train_accuracy_ema=0.4,
        development_loss=0.9,
        development_accuracy=0.4,
        representation_rank=12,
        rank_fraction=0.75,
        current_spec=spec,
    )
    assert decision.action == "NOOP"
    assert "POST_MUTATION_ATTEMPT_COOLDOWN" in decision.reason_codes
    credited = controller.diagnose_and_decide(
        step=400,
        train_loss_ema=0.8,
        train_accuracy_ema=0.45,
        development_loss=0.8,
        development_accuracy=0.45,
        representation_rank=12,
        rank_fraction=0.75,
        current_spec=ArchitectureSpec(100, 32, 3),
    )
    assert credited.diagnostic.last_growth_relative_gain == pytest.approx(0.2)


def test_blocks_only_follow_maximum_width() -> None:
    controller = _controller()
    assert controller.next_growth_spec(ArchitectureSpec(100, 32, 3)) == ArchitectureSpec(
        100, 64, 3
    )
    assert controller.next_growth_spec(ArchitectureSpec(100, 64, 3)) == ArchitectureSpec(
        100, 64, 3, 1
    )
    assert controller.next_growth_spec(ArchitectureSpec(100, 64, 3, 1)) is None
