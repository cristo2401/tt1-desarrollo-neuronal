from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from neurodev_phase5sol1.controller import DEFAULT_OPTIONS, DetachedObservation, OptionKind
from neurodev_phase5sol1.ecology import (
    RL_INTERNAL_DEVELOPMENT_SEED_OFFSET,
    EcologyFamily,
)
from neurodev_phase5sol1.rl_ecology_pilot import (
    RL_ECOLOGY_PAIR_SCHEMA,
    RL_ECOLOGY_RUN_SCHEMA,
    RLEcologyCondition,
    RLEcologyPilotArtifact,
    RLEcologyPilotConfig,
    RLInheritanceCondition,
    _finish_pending_step,
    _PendingStructuralDecision,
    counterbalanced_rl_order,
    run_paired_rl_ecology_pilot,
    run_rl_ecology_pilot,
    write_rl_ecology_artifact,
)


class _DeterministicEnvironment:
    def __init__(self, observation_dimension: int, action_count: int) -> None:
        self.observation_dimension = observation_dimension
        self.action_count = action_count
        self.timestep = 0
        self.observation = torch.zeros(observation_dimension, dtype=torch.float32)
        self.actions: list[int] = []
        self.closed = False

    def reset(self, *, seed: int) -> tuple[object, dict[str, object]]:
        self.timestep = 0
        self.observation = torch.tensor(
            [(seed % 19 + index) / 19.0 for index in range(self.observation_dimension)],
            dtype=torch.float32,
        )
        return self.observation.clone(), {}

    def step(self, action: int) -> tuple[object, float, bool, bool, dict[str, object]]:
        if isinstance(action, bool) or not 0 <= action < self.action_count:
            raise AssertionError("environment received a non-DQN action")
        self.actions.append(action)
        self.timestep += 1
        self.observation = self.observation * 0.5 + 0.1 * (action + 1)
        reward = float(action == self.timestep % self.action_count)
        return self.observation.clone(), reward, self.timestep >= 3, False, {}

    def close(self) -> None:
        self.closed = True


class _Factory:
    def __init__(self, observation_dimension: int, action_count: int) -> None:
        self.observation_dimension = observation_dimension
        self.action_count = action_count
        self.instances: list[_DeterministicEnvironment] = []

    def __call__(self) -> _DeterministicEnvironment:
        environment = _DeterministicEnvironment(
            self.observation_dimension,
            self.action_count,
        )
        self.instances.append(environment)
        return environment


def _factories() -> tuple[
    dict[EcologyFamily, Callable[[], _DeterministicEnvironment]],
    dict[EcologyFamily, _Factory],
]:
    audit = {
        EcologyFamily.CARTPOLE: _Factory(4, 2),
        EcologyFamily.ACROBOT: _Factory(6, 3),
    }
    return {family: factory for family, factory in audit.items()}, audit


def _tiny_config(*, supported_ppo: bool = False) -> RLEcologyPilotConfig:
    return RLEcologyPilotConfig(
        environment_steps_per_life=6 if supported_ppo else 4,
        evaluation_steps_per_life=2,
        replay_capacity=8,
        replay_batch_size=2,
        learning_starts=2,
        dqn_update_interval=2,
        gradient_updates_per_interval=1,
        target_sync_interval=2,
        epsilon_decay_steps=4,
        structural_decision_interval=2,
        maximum_plan_skills=5,
        ppo_epochs=1,
        ppo_minibatch_lives=1,
        ppo_minimum_rollout_decisions=2 if supported_ppo else 3,
    )


@pytest.mark.parametrize("condition", list(RLEcologyCondition))
def test_all_conditions_use_real_online_dqn_and_matched_inner_work(
    condition: RLEcologyCondition,
) -> None:
    factories, audit = _factories()
    config = _tiny_config()
    artifact = run_rl_ecology_pilot(
        seed=20,
        condition=condition,
        inheritance_condition=RLInheritanceCondition.FULL,
        environment_factories=factories,
        config=config,
    )

    assert artifact.payload["schema"] == RL_ECOLOGY_RUN_SCHEMA
    assert artifact.payload["online_environment_interactions"] is True
    assert artifact.payload["action_imitation_objective"] is False
    assert artifact.payload["environment_action_controller"] == "DQN_EPSILON_GREEDY"
    assert artifact.payload["outer_ppo_scope"] == "SLOW_PRIMITIVE_PLAN_ONLY"
    assert artifact.payload["seed_namespace"] == "INTERNAL_DEVELOPMENT"
    assert artifact.payload["validation_access"] is False
    assert artifact.payload["sealed_test_access"] is False
    assert artifact.payload["matched_work_contract"]["determinism"] == {
        "fail_closed": True,
        "torch_deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }

    lives = artifact.payload["lives"]
    assert isinstance(lives, list)
    assert len(lives) == 2
    for life in lives:
        assert isinstance(life, dict)
        training = life["training"]
        evaluation = life["evaluation"]
        resources = life["resources"]
        seeds = life["seeds"]
        assert isinstance(training, dict)
        assert isinstance(evaluation, dict)
        assert isinstance(resources, dict)
        assert isinstance(seeds, dict)
        assert training["environment_steps"] == config.environment_steps_per_life
        assert training["dqn_updates"] == config.expected_dqn_updates_per_life
        assert evaluation["environment_steps"] == config.evaluation_steps_per_life
        assert evaluation["evaluation_calls"] == 1
        assert evaluation["hash_invariant"] is True
        assert evaluation["frozen_state_sha256_before"] == evaluation[
            "frozen_state_sha256_after"
        ]
        assert resources["total_environment_interactions"] == (
            config.environment_steps_per_life + config.evaluation_steps_per_life
        )
        assert all(value >= RL_INTERNAL_DEVELOPMENT_SEED_OFFSET for value in seeds.values())
        assert life["structural_controller_environment_action_access"] is False
        assert life["source"]["source_parsed"] is False
        assert life["source"]["source_config_sha256"]
        inheritance = life["inheritance"]
        assert inheritance["fresh_phenotype_head"] is True
        assert inheritance["fresh_replay_empty_at_life_start"] is True
        assert inheritance["fresh_target_created_at_life_start"] is True
        assert inheritance["fresh_dqn_optimizer"] is True
        structural = life["structural"]
        assert structural["controller_calendar_access"] is False
        assert structural["constant_zero_calendar_features"] == [
            "epsilon",
            "interaction_fraction",
            "replay_fraction",
            "update_fraction",
        ]
        assert structural["semantics_free_aliases_masked"] == [
            "REUSE",
            "MATURE",
            "PROTECT",
        ]

    assert all(instance.closed for factory in audit.values() for instance in factory.instances)
    assert artifact.payload["matched_work_contract"]["same_environment_steps"] is True
    assert artifact.payload["matched_work_contract"]["same_dqn_updates"] is True
    assert artifact.payload["matched_work_contract"]["same_evaluation_steps"] is True

    plans = [life["structural"]["final_plan"]["skills"] for life in lives]
    assert all(len(plan) <= config.maximum_plan_skills for plan in plans)
    if condition is RLEcologyCondition.NO_PRIMITIVES:
        assert plans == [[], []]
    elif condition is RLEcologyCondition.ALL_COMPATIBLE:
        assert [len(plan) for plan in plans] == [3, 5]
    elif condition is RLEcologyCondition.PPO_STRUCTURAL:
        assert all(
            life["structural"]["ppo_status"] == "UNDER_SUPPORTED_NO_UPDATE"
            for life in lives
        )
        assert all(
            decision["environment_action_control"] is False
            for life in lives
            for decision in life["structural"]["plan_decisions"]
        )
        forbidden_aliases = {"REUSE", "MATURE", "PROTECT"}
        clock_features = {
            "epsilon",
            "interaction_fraction",
            "replay_fraction",
            "update_fraction",
        }
        for life in lives:
            structural = life["structural"]
            for decision in structural["plan_decisions"]:
                assert forbidden_aliases.isdisjoint(decision["legal_options"])
                assert all(decision["telemetry"][name] == 0.0 for name in clock_features)
            reward_audits = structural["factual_reward_audit"]
            assert len(reward_audits) == structural["factual_rollout_steps"]
            for audit in reward_audits:
                expected = audit["normalized_completed_episode_return"]
                assert audit["structural_reward"] == pytest.approx(expected)
                assert audit["reward_definition"] == (
                    "MEAN_COMPLETED_EPISODE_RETURN_OVER_MAXIMUM_EPISODE_STEPS"
                )
                assert audit["partial_episode_return_imputed"] is False
                assert audit["td_error_is_diagnostic_not_rewarded"] is True


def test_paired_full_vs_reset_inherits_all_applicable_state_and_updates_real_ppo() -> None:
    factories, _ = _factories()
    config = _tiny_config(supported_ppo=True)
    artifact = run_paired_rl_ecology_pilot(
        seed=22,
        condition=RLEcologyCondition.PPO_STRUCTURAL,
        environment_factories=factories,
        config=config,
    )

    assert artifact.payload["schema"] == RL_ECOLOGY_PAIR_SCHEMA
    assert artifact.payload["paired_audit"]["same_first_life_training_stream"] is True
    assert artifact.payload["paired_audit"]["same_work_contract"] is True
    branches = artifact.payload["branches"]
    full_second = branches["FULL"]["lives"][1]
    reset_second = branches["RESET"]["lives"][1]
    assert full_second["inheritance"]["genome_transport_applied"] is True
    assert full_second["inheritance"]["regulatory_dna_transport_applied"] is True
    assert full_second["inheritance"]["ppo_transport_applied"] is True
    assert full_second["inheritance"]["ppo_optimizer_slots_inherited"] is False
    assert full_second["inheritance"]["ppo_recurrent_hidden_inherited"] is False
    assert full_second["inheritance"]["ppo_optimizer_fresh_before_training"] is True
    assert full_second["inheritance"]["ppo_recurrent_hidden_fresh_before_training"] is True
    assert full_second["inheritance"]["ppo_lineage_state_scope"] == (
        "HERITABLE_POLICY_SUPPORT_OOD_DUALS_HPARAMS_NO_OPTIMIZER_NO_HIDDEN"
    )
    assert reset_second["inheritance"]["genome_transport_applied"] is False
    assert reset_second["inheritance"]["regulatory_dna_transport_applied"] is False
    assert reset_second["inheritance"]["ppo_transport_applied"] is False
    assert reset_second["inheritance"]["ppo_optimizer_slots_inherited"] is False
    assert reset_second["inheritance"]["ppo_recurrent_hidden_inherited"] is False
    for branch in branches.values():
        assert all(
            life["structural"]["ppo_status"]
            == "UPDATED_FROM_FACTUAL_OUTER_ROLLOUT"
            for life in branch["lives"]
        )
        assert all(life["structural"]["ppo_update"] is not None for life in branch["lives"])
        assert branch["ppo_optimizer_slots_in_lineage"] is False
        assert branch["ppo_recurrent_hidden_in_lineage"] is False


def test_structural_reward_distinguishes_episode_length_with_constant_step_reward() -> None:
    observation = DetachedObservation.from_mapping({"safe_signal": 0.0})
    legal = torch.zeros(len(DEFAULT_OPTIONS), dtype=torch.bool)
    legal[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = True

    def reward_for_episode(*, steps: int, reward_per_step: float) -> float:
        pending = _PendingStructuralDecision(
            observation=observation,
            legal_actions=legal,
            deployed_action=OptionKind.NOOP,
            behavior_log_probability=0.0,
            maximum_episode_steps=10,
            duration=steps,
            environment_reward_sum=steps * reward_per_step,
            completed_episode_return_sum=steps * reward_per_step,
            completed_episodes=1,
            terminated_episodes=1,
        )
        factual, audit = _finish_pending_step(
            pending,
            next_observation=observation,
            next_legal=legal,
            terminal=True,
        )
        assert factual.reward == audit["structural_reward"]
        return factual.reward

    assert reward_for_episode(steps=8, reward_per_step=1.0) > reward_for_episode(
        steps=2, reward_per_step=1.0
    )
    assert reward_for_episode(steps=2, reward_per_step=-1.0) > reward_for_episode(
        steps=8, reward_per_step=-1.0
    )


def test_counterbalance_is_complete_and_seed_deterministic() -> None:
    assert counterbalanced_rl_order(2) == (
        EcologyFamily.CARTPOLE,
        EcologyFamily.ACROBOT,
    )
    assert counterbalanced_rl_order(3) == (
        EcologyFamily.ACROBOT,
        EcologyFamily.CARTPOLE,
    )
    with pytest.raises(ValueError):
        counterbalanced_rl_order(-1)


def test_all_compatible_fails_before_running_when_plan_cap_is_too_small() -> None:
    factories, audit = _factories()
    config = RLEcologyPilotConfig(
        environment_steps_per_life=4,
        evaluation_steps_per_life=2,
        replay_capacity=8,
        replay_batch_size=2,
        learning_starts=2,
        dqn_update_interval=2,
        target_sync_interval=2,
        epsilon_decay_steps=4,
        structural_decision_interval=2,
        maximum_plan_skills=4,
    )

    with pytest.raises(ValueError, match="cover every compatible primitive"):
        run_rl_ecology_pilot(
            seed=23,
            condition=RLEcologyCondition.ALL_COMPATIBLE,
            inheritance_condition=RLInheritanceCondition.FULL,
            environment_factories=factories,
            config=config,
        )
    assert not any(factory.instances for factory in audit.values())


def test_artifact_is_json_primitive_hashed_and_atomic_no_overwrite(tmp_path: Path) -> None:
    factories, _ = _factories()
    artifact = run_rl_ecology_pilot(
        seed=24,
        condition=RLEcologyCondition.NO_PRIMITIVES,
        inheritance_condition=RLInheritanceCondition.RESET,
        environment_factories=factories,
        config=_tiny_config(),
    )
    assert RLEcologyPilotArtifact.create(artifact.payload).artifact_sha256 == (
        artifact.artifact_sha256
    )
    json.dumps(artifact.to_dict(), allow_nan=False)

    target = tmp_path / "nested" / "artifact.json"
    write_rl_ecology_artifact(target, artifact)
    assert json.loads(target.read_text(encoding="utf-8"))["artifact_sha256"] == (
        artifact.artifact_sha256
    )
    with pytest.raises(FileExistsError):
        write_rl_ecology_artifact(target, artifact)
    assert not list(target.parent.glob(".*.tmp"))


def test_factory_boundary_fails_closed_before_any_partial_artifact() -> None:
    factories, _ = _factories()
    factories.pop(EcologyFamily.ACROBOT)
    with pytest.raises(ValueError, match="exactly CartPole and Acrobot"):
        run_rl_ecology_pilot(
            seed=26,
            condition=RLEcologyCondition.NO_PRIMITIVES,
            inheritance_condition=RLInheritanceCondition.RESET,
            environment_factories=factories,
            config=_tiny_config(),
        )
