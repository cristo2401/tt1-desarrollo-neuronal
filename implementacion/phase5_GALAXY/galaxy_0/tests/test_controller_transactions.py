from __future__ import annotations

import torch

from neurodev_galaxy0.arena import FEATURE_NAMES, ProbeSignature
from neurodev_galaxy0.contracts import ACTION_INDEX, ActionKind, Galaxy0Config
from neurodev_galaxy0.controller import SupportAwareController, TrainingExample
from neurodev_galaxy0.experiment import TrialResult
from neurodev_galaxy0.transactions import validate_transaction


def _signature(value: float, layout: int = 0) -> ProbeSignature:
    features = [value for _ in FEATURE_NAMES]
    features[0:3] = [float(index == layout) for index in range(3)]
    return ProbeSignature(tuple(features))


def _example(value: float, best: ActionKind) -> TrainingExample:
    advantages = [0.0 for _ in ActionKind]
    advantages[ACTION_INDEX[best]] = 0.25
    legal = [False for _ in ActionKind]
    legal[ACTION_INDEX[ActionKind.NOOP]] = True
    legal[ACTION_INDEX[ActionKind.GLOBAL_ATTENTION]] = True
    legal[ACTION_INDEX[ActionKind.BOTTLENECK_RESIDUAL]] = True
    return TrainingExample(_signature(value), tuple(advantages), tuple(legal))


def test_support_controller_learns_and_abstains_ood() -> None:
    config = Galaxy0Config(
        discovery_seeds=(1,),
        evaluation_seeds=(2,),
        controller_epochs=120,
        ensemble_size=3,
        minimum_action_support=2,
    )
    controller = SupportAwareController(config, device=torch.device("cpu"))
    examples = [
        _example(-0.2, ActionKind.BOTTLENECK_RESIDUAL),
        _example(-0.1, ActionKind.BOTTLENECK_RESIDUAL),
        _example(0.1, ActionKind.GLOBAL_ATTENTION),
        _example(0.2, ActionKind.GLOBAL_ATTENTION),
    ]
    audit = controller.fit(examples, seed=8)
    assert audit["episodes"] == 4
    decision = controller.select(
        _signature(0.15),
        (ActionKind.NOOP, ActionKind.BOTTLENECK_RESIDUAL, ActionKind.GLOBAL_ATTENTION),
    )
    assert not decision.ood
    assert decision.action in {ActionKind.GLOBAL_ATTENTION, ActionKind.BOTTLENECK_RESIDUAL}
    ood = controller.select(
        _signature(100.0),
        (ActionKind.NOOP, ActionKind.GLOBAL_ATTENTION),
    )
    assert ood.action is ActionKind.NOOP
    assert ood.ood and ood.fallback


def _trial(action: ActionKind, utility: float, endpoint: float) -> TrialResult:
    return TrialResult(
        action=action,
        curve=(0.5, endpoint),
        acquisition_auc=(0.5 + endpoint) / 2,
        endpoint_accuracy=endpoint,
        endpoint_skill=0.0,
        utility=utility,
        frozen_accuracy=endpoint,
        active_parameters=1,
        resident_parameters=2,
        training_examples=3,
        model_sha256=("a" if action is ActionKind.NOOP else "b") * 64,
        final_gain=0.0,
    )


def test_transaction_commits_and_rolls_back() -> None:
    config = Galaxy0Config(discovery_seeds=(1,), evaluation_seeds=(2,))
    trials = {
        ActionKind.NOOP: _trial(ActionKind.NOOP, 0.5, 0.5),
        ActionKind.GLOBAL_ATTENTION: _trial(ActionKind.GLOBAL_ATTENTION, 0.6, 0.58),
    }
    accepted = validate_transaction(ActionKind.GLOBAL_ATTENTION, trials, config)
    assert accepted.accepted
    assert accepted.deployed_action is ActionKind.GLOBAL_ATTENTION
    damaged = dict(trials)
    damaged[ActionKind.GLOBAL_ATTENTION] = _trial(ActionKind.GLOBAL_ATTENTION, 0.6, 0.4)
    rejected = validate_transaction(ActionKind.GLOBAL_ATTENTION, damaged, config)
    assert rejected.rolled_back
    assert rejected.deployed_action is ActionKind.NOOP
