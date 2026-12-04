from __future__ import annotations

import torch

from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator
from neurodev_phase3.regulation.controls import RegulatorObservation
from neurodev_phase3.regulation.sample_weighting import (
    apply_lr_multiplier,
    normalized_sample_weights,
)


def _observation(**changes: float) -> RegulatorObservation:
    values = {
        "train_loss": 1.0,
        "validation_loss": 1.0,
        "plateau": 0.0,
        "gradient_instability": 0.0,
        "forgetting": 0.0,
        "interference": 0.0,
        "novelty": 0.0,
        "recent_mutation": 0.0,
    }
    values.update(changes)
    return RegulatorObservation(**values)


def test_lr_multiplier_is_bounded() -> None:
    regulator = AdaptiveRuleRegulator()
    for _ in range(20):
        controls = regulator.update(
            _observation(
                plateau=1.0,
                gradient_instability=1.0,
                forgetting=1.0,
                interference=1.0,
                novelty=1.0,
                recent_mutation=1.0,
            )
        )
        assert 0.5 <= controls.lr_multiplier <= 2.0
        assert 0 <= controls.replay_ratio <= 0.5


def test_replay_ratio_is_bounded() -> None:
    regulator = AdaptiveRuleRegulator()
    for _ in range(20):
        controls = regulator.update(_observation(forgetting=1.0, interference=1.0))
        assert 0 <= controls.replay_ratio <= 0.5


def test_regulator_directional_response() -> None:
    unstable = AdaptiveRuleRegulator().update(_observation(gradient_instability=1.0))
    forgetting = AdaptiveRuleRegulator().update(_observation(forgetting=1.0))
    plateau = AdaptiveRuleRegulator().update(_observation(plateau=1.0))
    assert unstable.lr_multiplier < 1.0
    assert forgetting.replay_ratio > 0.0
    assert plateau.lr_multiplier > 1.0


def test_regulator_returns_to_identity_when_stable() -> None:
    regulator = AdaptiveRuleRegulator()
    regulator.update(_observation(gradient_instability=1.0, forgetting=1.0))
    initial_distance = abs(regulator.controls.lr_multiplier - 1) + regulator.controls.replay_ratio
    for _ in range(20):
        regulator.update(_observation())
    final_distance = abs(regulator.controls.lr_multiplier - 1) + regulator.controls.replay_ratio
    assert final_distance < initial_distance


def test_sample_weights_are_positive() -> None:
    labels = torch.tensor([0, 0, 1, 2])
    weights = normalized_sample_weights(labels, ((0, 0.25), (1, 4.0), (2, 2.0)))
    assert torch.all(weights > 0)
    assert torch.isclose(weights.mean(), torch.tensor(1.0))


def test_sample_weights_have_mean_one() -> None:
    labels = torch.tensor([0, 0, 1, 2])
    weights = normalized_sample_weights(labels, ((0, 0.25), (1, 4.0), (2, 2.0)))
    assert torch.isclose(weights.mean(), torch.tensor(1.0))


def test_lr_multiplier_changes_groups_without_optimizer_step() -> None:
    groups: list[dict[str, object]] = [{"lr": 0.001}, {"lr": 0.0005}]
    apply_lr_multiplier(groups, (0.001, 0.0005), 0.5)
    assert groups[0]["lr"] == 0.0005
    assert groups[1]["lr"] == 0.00025


def test_regulator_state_roundtrip() -> None:
    regulator = AdaptiveRuleRegulator()
    regulator.update(_observation(forgetting=1.0))
    restored = AdaptiveRuleRegulator()
    restored.load_state_dict(regulator.state_dict())
    assert restored.state_dict() == regulator.state_dict()
