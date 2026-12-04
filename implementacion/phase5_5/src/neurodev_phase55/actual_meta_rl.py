"""Meta-RL recurrente entrenado con resultados reales de organismos pequenos."""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

import torch
from neurodev_phase5.experiments.learned_suite import (
    HISTORIES,
    LearnedStructuralNeedSuite,
    NeedVariant,
    SuitePartition,
)
from torch import Tensor

from neurodev_phase55.controller import (
    ControllerConfig,
    JointActorCritic,
    Normalizer,
    OptionJointActorCritic,
    apply_genome_option,
    estimate_utilities,
    make_state,
)
from neurodev_phase55.modules import EXPERT_KINDS, JointModularOrganism
from neurodev_phase55.trial_bank import TrialRecord, batch_descriptors


@dataclass(frozen=True, slots=True)
class ActualMetaRLConfig:
    updates: int = 72
    episodes_per_update: int = 4
    episode_length: int = 8
    organism_steps_per_task: int = 10
    batch_size: int = 112
    replay_batch_size: int = 40
    evaluation_size: int = 384
    model_dimension: int = 48
    learning_rate_organism: float = 9.0e-4


@dataclass(slots=True)
class ActualEpisode:
    states: list[Tensor]
    genomes: list[Tensor]
    phenotype_actions: list[int]
    option_actions: list[int]
    old_log_probabilities: list[float]
    rewards: list[float]
    advantages: list[float]
    returns: list[float]


def _accuracy(
    model: JointModularOrganism,
    observations: Tensor,
    targets: Tensor,
    expert_index: int,
) -> float:
    model.eval()
    with torch.inference_mode():
        logits, _ = model(observations, mode="hard", forced_index=expert_index)
        return float((logits.argmax(dim=-1) == targets).float().mean().cpu())


def _novelty(
    descriptors: tuple[float, ...], previous: tuple[float, ...] | None
) -> float:
    if previous is None:
        return 1.0
    difference = torch.tensor(descriptors) - torch.tensor(previous)
    return float(difference.square().mean().sqrt().clamp_max(5.0))


def _build_tasks(
    history: str, episode_seed: int, length: int
) -> tuple[NeedVariant, ...]:
    needs = HISTORIES[history]
    return tuple(
        NeedVariant(
            needs[index % len(needs)],
            episode_seed % 997 + index,
            0.84 + 0.08 * ((episode_seed + index) % 5),
        )
        for index in range(length)
    )


def _route_index(
    model: JointModularOrganism,
    phenotype_index: int,
    utilities: tuple[float, ...],
) -> tuple[int, bool]:
    kind = EXPERT_KINDS[phenotype_index]
    for index, present in enumerate(model.kinds):
        if present is kind:
            return index, False
    if len(model.experts) < model.maximum_branches:
        return model.add_expert(kind), True
    available = max(
        range(len(model.kinds)),
        key=lambda index: utilities[EXPERT_KINDS.index(model.kinds[index])],
    )
    return available, False


def collect_actual_episode(
    *,
    controller: OptionJointActorCritic,
    normalizer: Normalizer,
    records: list[TrialRecord],
    controller_config: ControllerConfig,
    actual_config: ActualMetaRLConfig,
    episode_seed: int,
    device: torch.device,
) -> ActualEpisode:
    torch.manual_seed(episode_seed)
    random_state = random.Random(episode_seed)
    history = random_state.choice(sorted(HISTORIES))
    tasks = _build_tasks(history, episode_seed, actual_config.episode_length)
    suite = LearnedStructuralNeedSuite(episode_seed, sequence_length=24, dimension=16)
    organism = JointModularOrganism(
        model_dimension=actual_config.model_dimension,
        maximum_branches=controller_config.maximum_branches,
    ).to(device)
    optimizer = torch.optim.AdamW(
        organism.parameters(), lr=actual_config.learning_rate_organism, weight_decay=1.0e-4
    )
    counts = (1,) + (0,) * (len(EXPERT_KINDS) - 1)
    genome = (0.0,) * len(EXPERT_KINDS)
    recurrent = torch.zeros(
        1, controller_config.hidden_dimension, dtype=torch.float32, device=device
    )
    previous_reward = 0.0
    running_reward = 0.0
    previous_descriptors: tuple[float, ...] | None = None
    route_for_task: list[int] = []
    peaks: list[float] = []
    episode = ActualEpisode([], [], [], [], [], [], [], [])
    values: list[float] = []
    controller.eval()
    for task_index, task in enumerate(tasks):
        probe = suite.sample(
            task,
            actual_config.evaluation_size,
            partition=SuitePartition.EVO,
            step=700_000 + task_index,
            device=device,
        )
        descriptors = batch_descriptors(probe.observations)
        utilities = estimate_utilities(descriptors, records)
        state = make_state(
            descriptors=descriptors,
            utilities=utilities,
            counts=counts,
            genome=genome,
            step_fraction=task_index / max(1, actual_config.episode_length - 1),
            parameter_pressure=organism.parameter_count / 500_000.0,
            previous_reward=previous_reward,
            running_reward=running_reward,
            novelty=_novelty(descriptors, previous_descriptors),
        )
        normalized = normalizer.apply(state.to(device)).unsqueeze(0)
        raw_genome = torch.tensor(genome, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.inference_mode():
            phenotype_logits, option_logits, value, _, next_recurrent = controller(
                normalized, raw_genome, recurrent
            )
            phenotype_distribution = torch.distributions.Categorical(logits=phenotype_logits)
            option_distribution = torch.distributions.Categorical(logits=option_logits)
            phenotype_action = phenotype_distribution.sample()  # type: ignore[no-untyped-call]
            option_action = option_distribution.sample()  # type: ignore[no-untyped-call]
            log_probability = phenotype_distribution.log_prob(  # type: ignore[no-untyped-call]
                phenotype_action
            ) + option_distribution.log_prob(  # type: ignore[no-untyped-call]
                option_action
            )
        recurrent = next_recurrent
        expert_index, added = _route_index(
            organism, int(phenotype_action.item()), utilities
        )
        if added:
            optimizer.add_param_group(
                {"params": list(organism.experts[expert_index].parameters())}
            )
            organism.expose(expert_index)
        chosen_kind = organism.kinds[expert_index]
        updated_counts = list(counts)
        updated_counts[EXPERT_KINDS.index(chosen_kind)] += 1
        counts = tuple(updated_counts)
        initial_accuracy = _accuracy(
            organism, probe.observations, probe.targets, expert_index
        )
        for step in range(actual_config.organism_steps_per_task):
            batch = suite.sample(
                task,
                actual_config.batch_size,
                partition=SuitePartition.EVO,
                step=task_index * 1000 + step,
                device=device,
            )
            organism.train()
            optimizer.zero_grad(set_to_none=True)
            logits, _ = organism(
                batch.observations, mode="hard", forced_index=expert_index
            )
            loss = torch.nn.functional.cross_entropy(logits.float(), batch.targets)
            if task_index > 0:
                replay_index = (step + episode_seed) % task_index
                replay = suite.sample(
                    tasks[replay_index],
                    actual_config.replay_batch_size,
                    partition=SuitePartition.EVO,
                    step=500_000 + task_index * 1000 + step,
                    device=device,
                )
                replay_logits, _ = organism(
                    replay.observations,
                    mode="hard",
                    forced_index=route_for_task[replay_index],
                )
                loss = loss + 0.40 * torch.nn.functional.cross_entropy(
                    replay_logits.float(), replay.targets
                )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(organism.parameters(), 3.0)
            optimizer.step()
        final_accuracy = _accuracy(
            organism, probe.observations, probe.targets, expert_index
        )
        retained: list[float] = []
        damage: list[float] = []
        for previous_index, previous_task in enumerate(tasks[:task_index]):
            evaluation = suite.sample(
                previous_task,
                actual_config.evaluation_size,
                partition=SuitePartition.EVO,
                step=800_000 + task_index,
                device=device,
            )
            accuracy = _accuracy(
                organism,
                evaluation.observations,
                evaluation.targets,
                route_for_task[previous_index],
            )
            retained.append(accuracy)
            damage.append(max(0.0, peaks[previous_index] - accuracy))
            peaks[previous_index] = max(peaks[previous_index], accuracy)
        retention = statistics.mean(retained) if retained else 0.5
        forgetting = statistics.mean(damage) if damage else 0.0
        adaptation = final_accuracy - initial_accuracy
        option = int(option_action.item())
        next_genome = apply_genome_option(
            genome,
            int(phenotype_action.item()),
            option,
            controller_config.genome_step,
        )
        write_cost = 0.012 if option != 0 else 0.0
        gene_cost = 0.012 * statistics.mean(abs(value) for value in next_genome)
        structural_cost = 0.010 * organism.parameter_count / 500_000.0
        reward = (
            0.75 * adaptation
            + 0.25 * (final_accuracy - 0.5)
            + 0.40 * (retention - 0.5)
            - 0.55 * forgetting
            - write_cost
            - gene_cost
            - structural_cost
        )
        episode.states.append(state)
        episode.genomes.append(torch.tensor(genome, dtype=torch.float32))
        episode.phenotype_actions.append(int(phenotype_action.item()))
        episode.option_actions.append(option)
        episode.old_log_probabilities.append(float(log_probability.item()))
        episode.rewards.append(float(reward))
        values.append(float(value.item()))
        route_for_task.append(expert_index)
        peaks.append(final_accuracy)
        genome = next_genome
        previous_reward = float(reward)
        running_reward = 0.85 * running_reward + 0.15 * float(reward)
        previous_descriptors = descriptors
    advantages = [0.0] * actual_config.episode_length
    gae = 0.0
    for task_index in reversed(range(actual_config.episode_length)):
        next_value = values[task_index + 1] if task_index + 1 < len(values) else 0.0
        delta = (
            episode.rewards[task_index]
            + controller_config.discount * next_value
            - values[task_index]
        )
        gae = (
            delta
            + controller_config.discount * controller_config.gae_lambda * gae
        )
        advantages[task_index] = gae
    episode.advantages = advantages
    episode.returns = [
        advantage + value for advantage, value in zip(advantages, values, strict=True)
    ]
    return episode


def _recompute_episodes(
    model: OptionJointActorCritic,
    normalizer: Normalizer,
    episodes: list[ActualEpisode],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    log_probabilities: list[Tensor] = []
    entropies: list[Tensor] = []
    values: list[Tensor] = []
    gates: list[Tensor] = []
    for episode in episodes:
        recurrent = torch.zeros(
            1, model.config.hidden_dimension, dtype=torch.float32, device=device
        )
        for index, state in enumerate(episode.states):
            normalized = normalizer.apply(state.to(device)).unsqueeze(0)
            genome = episode.genomes[index].to(device).unsqueeze(0)
            phenotype_logits, option_logits, value, gate, recurrent = model(
                normalized, genome, recurrent
            )
            phenotype_distribution = torch.distributions.Categorical(logits=phenotype_logits)
            option_distribution = torch.distributions.Categorical(logits=option_logits)
            phenotype_action = torch.tensor(
                [episode.phenotype_actions[index]], device=device
            )
            option_action = torch.tensor([episode.option_actions[index]], device=device)
            log_probabilities.append(
                phenotype_distribution.log_prob(  # type: ignore[no-untyped-call]
                    phenotype_action
                )
                + option_distribution.log_prob(  # type: ignore[no-untyped-call]
                    option_action
                )
            )
            entropies.append(
                phenotype_distribution.entropy()  # type: ignore[no-untyped-call]
                + option_distribution.entropy()  # type: ignore[no-untyped-call]
            )
            values.append(value)
            gates.append(gate.mean(dim=-1))
    return (
        torch.cat(log_probabilities),
        torch.cat(entropies),
        torch.cat(values),
        torch.cat(gates),
    )


def train_actual_option_controller(
    *,
    records: list[TrialRecord],
    phenotype_source: JointActorCritic,
    normalizer: Normalizer,
    seed: int,
    controller_config: ControllerConfig,
    actual_config: ActualMetaRLConfig,
    device: torch.device,
) -> tuple[OptionJointActorCritic, dict[str, float]]:
    torch.manual_seed(seed)
    model = OptionJointActorCritic(controller_config).to(device)
    model.initialize_phenotype(phenotype_source)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=controller_config.learning_rate,
    )
    recent_rewards: list[float] = []
    recent_options: list[int] = []
    for update in range(actual_config.updates):
        episodes = [
            collect_actual_episode(
                controller=model,
                normalizer=normalizer,
                records=records,
                controller_config=controller_config,
                actual_config=actual_config,
                episode_seed=seed * 100_003 + update * 101 + episode_index,
                device=device,
            )
            for episode_index in range(actual_config.episodes_per_update)
        ]
        old_log_probabilities = torch.tensor(
            [value for episode in episodes for value in episode.old_log_probabilities],
            dtype=torch.float32,
            device=device,
        )
        advantages = torch.tensor(
            [value for episode in episodes for value in episode.advantages],
            dtype=torch.float32,
            device=device,
        )
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1.0e-6)
        returns = torch.tensor(
            [value for episode in episodes for value in episode.returns],
            dtype=torch.float32,
            device=device,
        )
        model.train()
        for _epoch in range(controller_config.ppo_epochs):
            log_probs, entropy, predicted_values, gates = _recompute_episodes(
                model, normalizer, episodes, device
            )
            ratio = torch.exp(log_probs - old_log_probabilities)
            unclipped = ratio * advantages
            clipped = ratio.clamp(
                1.0 - controller_config.clip_ratio,
                1.0 + controller_config.clip_ratio,
            ) * advantages
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = (predicted_values - returns).square().mean()
            loss = (
                policy_loss
                + controller_config.value_weight * value_loss
                - controller_config.entropy_weight * entropy.mean()
                + 0.006 * gates.mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                1.0,
            )
            optimizer.step()
        recent_rewards.extend(value for episode in episodes for value in episode.rewards)
        recent_options.extend(value for episode in episodes for value in episode.option_actions)
        maximum = actual_config.episodes_per_update * actual_config.episode_length * 8
        recent_rewards = recent_rewards[-maximum:]
        recent_options = recent_options[-maximum:]
    option_counts = [recent_options.count(index) for index in range(5)]
    total = max(1, sum(option_counts))
    return model, {
        "mean_recent_actual_reward": float(statistics.mean(recent_rewards)),
        "minimum_recent_actual_reward": float(min(recent_rewards)),
        "maximum_recent_actual_reward": float(max(recent_rewards)),
        "option_keep_fraction": option_counts[0] / total,
        "option_commit_fraction": option_counts[1] / total,
        "option_decay_fraction": option_counts[2] / total,
        "option_erase_fraction": option_counts[3] / total,
        "option_consolidate_fraction": option_counts[4] / total,
        "actual_training_transitions": float(
            actual_config.updates
            * actual_config.episodes_per_update
            * actual_config.episode_length
        ),
        "organism_optimizer_steps": float(
            actual_config.updates
            * actual_config.episodes_per_update
            * actual_config.episode_length
            * actual_config.organism_steps_per_task
        ),
    }
