from __future__ import annotations

import copy
import math
from dataclasses import fields

import pytest
import torch

from neurodev_phase5sol1.controller import DEFAULT_OPTIONS, DetachedObservation, OptionKind
from neurodev_phase5sol1.meta_controller import (
    ConstraintCosts,
    FactualPPOStep,
    FactualRollout,
    MaskedRecurrentPPO,
    duration_aware_gae,
)
from neurodev_phase5sol1.transactions import state_sha256


def _observation(value: float) -> DetachedObservation:
    return DetachedObservation.from_mapping({"entropy": value, "loss_slope": -0.5 * value})


def _legal(*options: OptionKind) -> torch.Tensor:
    mask = torch.zeros(len(DEFAULT_OPTIONS), dtype=torch.bool)
    mask[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = True
    for option in options:
        mask[DEFAULT_OPTIONS.index(option)] = True
    return mask


def _controller(
    *,
    minimum_support: int = 2,
    initialization_seed: int = 71,
    device: torch.device | str = "cpu",
) -> MaskedRecurrentPPO:
    return MaskedRecurrentPPO(
        2,
        hidden_dimension=12,
        learning_rate=1e-3,
        constraint_limits=ConstraintCosts(0.1, 0.2, 0.05),
        lagrangian_learning_rate=0.2,
        minimum_observation_support=minimum_support,
        initialization_seed=initialization_seed,
        device=device,
    )


def _rollout(
    controller: MaskedRecurrentPPO,
    *,
    offset: float = 0.0,
    costs: ConstraintCosts | None = None,
    seed: int = 101,
) -> FactualRollout:
    resolved_costs = ConstraintCosts(0.4, 0.5, 0.3) if costs is None else costs
    observations = (
        _observation(0.2 + offset),
        _observation(0.5 + offset),
        _observation(0.8 + offset),
    )
    legal = _legal(OptionKind.EXPRESS, OptionKind.PRUNE)
    generator = torch.Generator().manual_seed(seed)
    controller.begin_life()
    steps: list[FactualPPOStep] = []
    for index in range(2):
        decision = controller.select(
            observations[index], legal, evaluation=False, generator=generator
        )
        steps.append(
            FactualPPOStep(
                observation=observations[index],
                next_observation=observations[index + 1],
                deployed_action=decision.option,
                behavior_log_probability=decision.behavior_log_probability,
                reward=0.25 + index * 0.1,
                duration=index + 1,
                terminal=index == 1,
                legal_actions=legal,
                next_legal_actions=legal,
                constraint_costs=resolved_costs,
            )
        )
    controller.end_life()
    return FactualRollout(tuple(steps))


def test_masks_are_strict_and_noop_is_always_legal() -> None:
    controller = _controller()
    controller.begin_life()
    invalid = torch.ones(len(DEFAULT_OPTIONS), dtype=torch.bool)
    invalid[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = False
    with pytest.raises(ValueError, match="NOOP"):
        controller.select(_observation(0.2), invalid, evaluation=False)

    legal = _legal(OptionKind.EXPRESS)
    for seed in range(8):
        decision = controller.select(
            _observation(0.2),
            legal,
            evaluation=False,
            generator=torch.Generator().manual_seed(seed),
        )
        assert decision.option in {OptionKind.NOOP, OptionKind.EXPRESS}
    controller.end_life()

    with pytest.raises(TypeError, match="torch.bool"):
        FactualPPOStep(
            observation=_observation(0.1),
            next_observation=_observation(0.2),
            deployed_action=OptionKind.NOOP,
            behavior_log_probability=0.0,
            reward=0.0,
            duration=1,
            terminal=True,
            legal_actions=torch.ones(len(DEFAULT_OPTIONS)),
            next_legal_actions=_legal(),
            constraint_costs=ConstraintCosts(0.0, 0.0, 0.0),
        )


def test_factual_rollout_schema_accepts_only_a_legal_deployed_action() -> None:
    field_names = {field.name for field in fields(FactualPPOStep)}
    assert "deployed_action" in field_names
    assert not {"proposed_action", "counterfactual_reward", "task_id", "family_id"} & field_names

    illegal = _legal(OptionKind.EXPRESS)
    with pytest.raises(ValueError, match="factually deployed"):
        FactualPPOStep(
            observation=_observation(0.1),
            next_observation=_observation(0.2),
            deployed_action=OptionKind.PRUNE,
            behavior_log_probability=-1.0,
            reward=0.3,
            duration=1,
            terminal=True,
            legal_actions=illegal,
            next_legal_actions=illegal,
            constraint_costs=ConstraintCosts(0.1, 0.2, 0.3),
        )

    with pytest.raises(ValueError, match="forbidden observation feature"):
        DetachedObservation.from_mapping({"task_id": 4.0, "entropy": 0.2})


def test_recurrent_hidden_state_resets_exactly_at_each_life() -> None:
    controller = _controller()
    legal = _legal(OptionKind.EXPRESS)
    controller.begin_life()
    zero = controller.recurrent_state
    first = controller.select(
        _observation(0.2),
        legal,
        evaluation=False,
        generator=torch.Generator().manual_seed(5),
    )
    hidden_after_first = controller.recurrent_state
    controller.select(
        _observation(0.7),
        legal,
        evaluation=False,
        generator=torch.Generator().manual_seed(6),
    )
    hidden_after_second = controller.recurrent_state
    assert zero is not None and hidden_after_first is not None and hidden_after_second is not None
    assert torch.count_nonzero(zero) == 0
    assert not torch.equal(hidden_after_first, hidden_after_second)

    controller.end_life()
    assert controller.recurrent_state is None
    controller.begin_life()
    reset_hidden = controller.recurrent_state
    assert reset_hidden is not None
    assert torch.equal(reset_hidden, zero)
    repeated = controller.select(
        _observation(0.2),
        legal,
        evaluation=False,
        generator=torch.Generator().manual_seed(5),
    )
    assert repeated.option is first.option
    assert repeated.behavior_log_probability == pytest.approx(first.behavior_log_probability)
    repeated_hidden = controller.recurrent_state
    assert repeated_hidden is not None
    assert torch.equal(repeated_hidden, hidden_after_first)
    controller.end_life()


def test_gae_uses_option_duration_and_keeps_cost_advantages_separate() -> None:
    rewards = torch.tensor([0.0, 1.0])
    values = torch.zeros(2)
    next_values = torch.zeros(2)
    terminals = torch.tensor([False, True])
    costs = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    limits = torch.zeros(3)
    one_step = duration_aware_gae(
        rewards=rewards,
        values=values,
        next_values=next_values,
        durations=torch.ones(2),
        terminals=terminals,
        constraint_costs=costs,
        constraint_limits=limits,
        discount=0.9,
        gae_lambda=0.8,
    )
    long_option = duration_aware_gae(
        rewards=rewards,
        values=values,
        next_values=next_values,
        durations=torch.tensor([3.0, 1.0]),
        terminals=terminals,
        constraint_costs=costs,
        constraint_limits=limits,
        discount=0.9,
        gae_lambda=0.8,
    )

    assert long_option.reward_advantages[0] < one_step.reward_advantages[0]
    assert torch.equal(one_step.reward_returns, one_step.reward_advantages)
    assert one_step.constraint_advantages.shape == (2, 3)
    assert one_step.constraint_advantages[0, 0] > one_step.constraint_advantages[1, 0]


def test_ppo_update_is_deterministic_and_gradients_remain_finite() -> None:
    first = _controller()
    second = _controller()
    rollouts = (
        _rollout(first),
        _rollout(first, offset=0.05, seed=103),
    )
    assert first.sha256() == second.sha256()

    first_stats = first.update(rollouts, epochs=3, minibatch_lives=1, seed=911)
    second_stats = second.update(rollouts, epochs=3, minibatch_lives=1, seed=911)

    assert first.sha256() == second.sha256()
    assert first_stats == second_stats
    assert math.isfinite(first_stats.total_loss)
    assert math.isfinite(first_stats.gradient_norm)
    gradients = [parameter.grad for parameter in first.parameters()]
    assert any(gradient is not None for gradient in gradients)
    assert all(gradient is None or bool(torch.isfinite(gradient).all()) for gradient in gradients)


def test_evaluation_falls_back_to_noop_outside_support_envelope() -> None:
    controller = _controller(minimum_support=2)
    rollout = _rollout(controller)
    controller.update((rollout,), epochs=1, minibatch_lives=1, seed=7)
    legal = _legal(OptionKind.EXPRESS, OptionKind.PRUNE)

    controller.begin_life()
    supported = controller.select(_observation(0.4), legal, evaluation=True)
    controller.end_life()
    assert not supported.out_of_support

    controller.begin_life()
    ood = controller.select(_observation(100.0), legal, evaluation=True)
    controller.end_life()
    assert ood.option is OptionKind.NOOP
    assert ood.fallback_to_noop
    assert ood.out_of_support
    assert ood.behavior_log_probability == 0.0
    assert ood.policy_probabilities == {OptionKind.NOOP.value: 1.0}


def test_lagrange_multipliers_increase_on_independent_cost_breaches() -> None:
    controller = _controller()
    rollout = _rollout(controller, costs=ConstraintCosts(1.0, 2.0, 0.8))
    reward_before = tuple(step.reward for step in rollout.steps)

    stats = controller.update((rollout,), epochs=1, minibatch_lives=1, seed=17)

    for name in ("damage", "compute", "churn"):
        assert stats.constraint_violations[name] > 0.0
        assert stats.multipliers_after[name] > stats.multipliers_before[name]
    assert tuple(step.reward for step in rollout.steps) == reward_before
    assert math.isfinite(stats.constraint_policy_loss)


def test_full_update_and_device_transfer_keep_model_duals_support_and_slots_colocated() -> None:
    rollout_builder = _controller()
    rollout = _rollout(rollout_builder)
    requested = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    controller = _controller(device=requested)
    assert controller.device == next(controller.model.parameters()).device
    controller.to("cpu").to(requested)
    target = controller.device

    controller.begin_life()
    hidden = controller.recurrent_state
    assert hidden is not None and hidden.device == target
    controller.end_life()

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        stats = controller.update((rollout,), epochs=1, minibatch_lives=1, seed=29)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    assert math.isfinite(stats.total_loss)
    assert controller.device == target
    assert controller.lagrangian.device == target
    assert controller.lagrangian.limits.device == target
    assert controller.lagrangian.multipliers.device == target
    assert controller.observation_min.device == target
    assert controller.observation_max.device == target
    assert all(parameter.device == target for parameter in controller.parameters())
    optimizer_tensors = [
        (name, value)
        for state in controller.optimizer.state.values()
        for name, value in state.items()
        if isinstance(value, torch.Tensor)
    ]
    assert optimizer_tensors
    assert all(
        value.device == (torch.device("cpu") if name == "step" else target)
        for name, value in optimizer_tensors
    )

    portable_sha256 = controller.sha256()
    controller.to("cpu")
    assert controller.sha256() == portable_sha256
    assert controller.lagrangian.limits.device.type == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in controller.parameters())
    assert all(
        value.device.type == "cpu"
        for state in controller.optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )


def test_versioned_state_round_trip_is_exact_and_excludes_runtime_hidden() -> None:
    source = _controller()
    source.update((_rollout(source),), epochs=2, minibatch_lives=1, seed=19)
    source.begin_life()
    source.select(_observation(0.4), _legal(OptionKind.EXPRESS), evaluation=True)
    assert source.recurrent_state is not None
    state = source.state_dict()
    assert "hidden" not in state

    restored = _controller()
    restored.load_state_dict(state)
    assert restored.recurrent_state is None
    assert restored.sha256() == source.sha256()
    assert state_sha256(restored.state_dict()) == state_sha256(state)

    detached = restored.state_dict()
    model = detached["model"]
    assert isinstance(model, dict)
    first_tensor = next(value for value in model.values() if isinstance(value, torch.Tensor))
    first_tensor.add_(100.0)
    assert restored.sha256() == source.sha256()

    corrupted = copy.deepcopy(state)
    corrupted["schema"] = "unsupported"
    before = restored.sha256()
    with pytest.raises(ValueError, match="unsupported"):
        restored.load_state_dict(corrupted)
    assert restored.sha256() == before


def test_heritable_state_excludes_optimizer_hidden_and_initialization_seed() -> None:
    source = _controller()
    source.update((_rollout(source),), epochs=1, minibatch_lives=1, seed=23)
    source.begin_life()
    source.select(_observation(0.4), _legal(OptionKind.EXPRESS), evaluation=True)
    assert source.optimizer.state
    assert source.recurrent_state is not None

    state = source.heritable_state_dict()
    assert "optimizer" not in state
    assert "hidden" not in state
    hyperparameters = state["hyperparameters"]
    assert isinstance(hyperparameters, dict)
    assert "initialization_seed" not in hyperparameters

    target = _controller(initialization_seed=991)
    target.load_heritable_state_dict(state)
    assert target.heritable_sha256() == source.heritable_sha256()
    assert not target.optimizer.state
    assert target.recurrent_state is None

    nonfresh = _controller(initialization_seed=997)
    nonfresh.begin_life()
    with pytest.raises(ValueError, match="recurrent state"):
        nonfresh.load_heritable_state_dict(state)
