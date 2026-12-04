"""Entrenamiento PPO curricular sobre el banco empírico de módulos."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

import torch
from neurodev_phase5.experiments.learned_suite import HISTORIES
from torch import Tensor

from neurodev_phase55.controller import (
    ControllerConfig,
    ControllerMode,
    JointActorCritic,
    Normalizer,
    SafeJointActorCritic,
    make_state,
    update_genome,
)
from neurodev_phase55.modules import EXPERT_KINDS
from neurodev_phase55.trial_bank import TrialRecord


@dataclass(slots=True)
class Rollout:
    states: list[Tensor]
    phenotype_actions: list[int]
    genotype_actions: list[int]
    old_log_probabilities: list[float]
    advantages: list[float]
    returns: list[float]
    rewards: list[float]


def _novelty(current: tuple[float, ...], previous: tuple[float, ...] | None) -> float:
    if previous is None:
        return 1.0
    difference = torch.tensor(current) - torch.tensor(previous)
    return float(difference.square().mean().sqrt().clamp_max(5.0))


def _sample_episode(
    records: list[TrialRecord], length: int, random_state: random.Random
) -> list[TrialRecord]:
    by_need: dict[str, list[TrialRecord]] = {}
    for record in records:
        by_need.setdefault(record.analysis_need, []).append(record)
    history = random_state.choice(sorted(HISTORIES))
    needs = HISTORIES[history]
    episode: list[TrialRecord] = []
    for step in range(length):
        candidates = by_need[needs[step % len(needs)].value]
        episode.append(random_state.choice(candidates))
    return episode


def _raw_state_samples(records: list[TrialRecord], seed: int, number: int = 4096) -> Tensor:
    random_state = random.Random(seed)
    states: list[Tensor] = []
    for _ in range(number):
        record = random_state.choice(records)
        counts = tuple(random_state.randint(0, 2) for _ in EXPERT_KINDS)
        genes = tuple(random_state.uniform(-0.6, 0.6) for _ in EXPERT_KINDS)
        states.append(
            make_state(
                descriptors=record.descriptors,
                utilities=record.utility_vector(),
                counts=counts,
                genome=genes,
                step_fraction=random_state.random(),
                parameter_pressure=sum(counts) / 6.0,
                previous_reward=random_state.uniform(-0.3, 0.7),
                running_reward=random_state.uniform(-0.3, 0.7),
                novelty=random_state.random(),
            )
        )
    return torch.stack(states)


def _step_reward(
    record: TrialRecord,
    phenotype_action: int,
    counts: tuple[int, ...],
    maximum_branches: int,
) -> tuple[float, tuple[int, ...]]:
    utilities = record.utility_vector()
    selected = phenotype_action
    next_counts = list(counts)
    distinct = sum(count > 0 for count in counts)
    is_new = counts[selected] == 0
    invalid = is_new and distinct >= maximum_branches
    if invalid:
        available = [index for index, count in enumerate(counts) if count > 0]
        selected = max(available, key=lambda index: utilities[index])
    else:
        next_counts[selected] += 1
    opportunity = utilities[selected] - max(utilities)
    parameter_cost = record.trials[selected].parameters / 100_000.0
    reward = 0.75 * (utilities[selected] - 0.48) + 0.55 * opportunity
    reward -= 0.025 * parameter_cost
    reward -= 0.035 if is_new else -0.012
    reward -= 0.20 if invalid else 0.0
    return float(reward), tuple(next_counts)


def collect_rollout(
    *,
    model: JointActorCritic,
    normalizer: Normalizer,
    records: list[TrialRecord],
    mode: ControllerMode,
    config: ControllerConfig,
    random_state: random.Random,
    device: torch.device,
) -> Rollout:
    rollout = Rollout([], [], [], [], [], [], [])
    model.eval()
    for _ in range(config.episodes_per_update):
        episode = _sample_episode(records, config.episode_length, random_state)
        counts = (1,) + (0,) * (len(EXPERT_KINDS) - 1)
        genome = (0.0,) * len(EXPERT_KINDS)
        previous_reward = 0.0
        running_reward = 0.0
        previous_descriptors: tuple[float, ...] | None = None
        episode_rewards: list[float] = []
        episode_values: list[float] = []
        start = len(rollout.states)
        for step, record in enumerate(episode):
            state = make_state(
                descriptors=record.descriptors,
                utilities=record.utility_vector(),
                counts=counts,
                genome=genome,
                step_fraction=step / max(1, config.episode_length - 1),
                parameter_pressure=sum(counts) / config.maximum_branches,
                previous_reward=previous_reward,
                running_reward=running_reward,
                novelty=_novelty(record.descriptors, previous_descriptors),
            )
            normalized = normalizer.apply(state.to(device)).unsqueeze(0)
            with torch.inference_mode():
                phenotype_logits, genotype_logits, value = model(normalized)
                phenotype_dist = torch.distributions.Categorical(logits=phenotype_logits)
                genotype_dist = torch.distributions.Categorical(logits=genotype_logits)
                phenotype_action = phenotype_dist.sample()  # type: ignore[no-untyped-call]
                if mode is ControllerMode.JOINT:
                    genotype_action = genotype_dist.sample()  # type: ignore[no-untyped-call]
                    total_log_prob = phenotype_dist.log_prob(  # type: ignore[no-untyped-call]
                        phenotype_action
                    )
                    total_log_prob = total_log_prob + genotype_dist.log_prob(  # type: ignore[no-untyped-call]
                        genotype_action
                    )
                else:
                    genotype_action = torch.zeros_like(phenotype_action)
                    total_log_prob = phenotype_dist.log_prob(  # type: ignore[no-untyped-call]
                        phenotype_action
                    )
            reward, counts = _step_reward(
                record,
                int(phenotype_action.item()),
                counts,
                config.maximum_branches,
            )
            if mode is ControllerMode.JOINT:
                genome = update_genome(
                    genome, int(genotype_action.item()), config.genome_step
                )
            rollout.states.append(state)
            rollout.phenotype_actions.append(int(phenotype_action.item()))
            rollout.genotype_actions.append(int(genotype_action.item()))
            rollout.old_log_probabilities.append(float(total_log_prob.item()))
            episode_rewards.append(reward)
            episode_values.append(float(value.item()))
            rollout.rewards.append(reward)
            previous_reward = reward
            running_reward = 0.85 * running_reward + 0.15 * reward
            previous_descriptors = record.descriptors
        advantages = [0.0] * len(episode_rewards)
        gae = 0.0
        for step in reversed(range(len(episode_rewards))):
            next_value = episode_values[step + 1] if step + 1 < len(episode_values) else 0.0
            delta = episode_rewards[step] + config.discount * next_value - episode_values[step]
            gae = delta + config.discount * config.gae_lambda * gae
            advantages[step] = gae
        rollout.advantages.extend(advantages)
        rollout.returns.extend(
            advantages[index] + episode_values[index]
            for index in range(len(episode_rewards))
        )
        if len(rollout.states) - start != config.episode_length:
            raise RuntimeError("incomplete episode")
    return rollout


def train_controller(
    *,
    records: list[TrialRecord],
    mode: ControllerMode,
    seed: int,
    config: ControllerConfig,
    device: torch.device,
) -> tuple[JointActorCritic, Normalizer, dict[str, float]]:
    torch.manual_seed(seed)
    random_state = random.Random(seed)
    normalizer = Normalizer.fit(_raw_state_samples(records, seed))
    model = JointActorCritic(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    recent_rewards: list[float] = []
    for _update in range(config.updates):
        rollout = collect_rollout(
            model=model,
            normalizer=normalizer,
            records=records,
            mode=mode,
            config=config,
            random_state=random_state,
            device=device,
        )
        states = normalizer.apply(torch.stack(rollout.states).to(device))
        phenotype_actions = torch.tensor(rollout.phenotype_actions, device=device)
        genotype_actions = torch.tensor(rollout.genotype_actions, device=device)
        old_log_probs = torch.tensor(rollout.old_log_probabilities, device=device)
        advantages = torch.tensor(rollout.advantages, device=device)
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1.0e-6)
        returns = torch.tensor(rollout.returns, device=device)
        indices = torch.arange(states.shape[0], device=device)
        model.train()
        for _epoch in range(config.ppo_epochs):
            shuffled = indices[torch.randperm(indices.numel(), device=device)]
            for offset in range(0, indices.numel(), config.minibatch_size):
                batch = shuffled[offset : offset + config.minibatch_size]
                phenotype_logits, genotype_logits, values = model(states[batch])
                phenotype_dist = torch.distributions.Categorical(logits=phenotype_logits)
                genotype_dist = torch.distributions.Categorical(logits=genotype_logits)
                log_probs = phenotype_dist.log_prob(  # type: ignore[no-untyped-call]
                    phenotype_actions[batch]
                )
                entropy = phenotype_dist.entropy()  # type: ignore[no-untyped-call]
                if mode is ControllerMode.JOINT:
                    log_probs = log_probs + genotype_dist.log_prob(  # type: ignore[no-untyped-call]
                        genotype_actions[batch]
                    )
                    entropy = entropy + genotype_dist.entropy()  # type: ignore[no-untyped-call]
                ratio = torch.exp(log_probs - old_log_probs[batch])
                unclipped = ratio * advantages[batch]
                clipped = ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
                policy_loss = -torch.minimum(unclipped, clipped * advantages[batch]).mean()
                value_loss = (values - returns[batch]).square().mean()
                loss = cast(
                    Tensor,
                    policy_loss
                    + config.value_weight * value_loss
                    - config.entropy_weight * entropy.mean(),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        recent_rewards.extend(rollout.rewards)
        recent_rewards = recent_rewards[-config.episodes_per_update * config.episode_length * 5 :]
    return model, normalizer, {
        "mean_recent_reward": float(sum(recent_rewards) / len(recent_rewards)),
        "minimum_recent_reward": float(min(recent_rewards)),
        "maximum_recent_reward": float(max(recent_rewards)),
        "training_transitions": float(
            config.updates * config.episodes_per_update * config.episode_length
        ),
    }


def collect_safe_rollout(
    *,
    model: SafeJointActorCritic,
    normalizer: Normalizer,
    records: list[TrialRecord],
    config: ControllerConfig,
    random_state: random.Random,
    device: torch.device,
) -> Rollout:
    """Rollout con costo de escritura y consistencia de memoria estructural."""

    rollout = Rollout([], [], [], [], [], [], [])
    model.eval()
    for _ in range(config.episodes_per_update):
        episode = _sample_episode(records, config.episode_length, random_state)
        counts = (1,) + (0,) * (len(EXPERT_KINDS) - 1)
        genome = (0.0,) * len(EXPERT_KINDS)
        previous_reward = 0.0
        running_reward = 0.0
        previous_descriptors: tuple[float, ...] | None = None
        structural_memory: dict[str, int] = {}
        episode_rewards: list[float] = []
        episode_values: list[float] = []
        for step, record in enumerate(episode):
            state = make_state(
                descriptors=record.descriptors,
                utilities=record.utility_vector(),
                counts=counts,
                genome=genome,
                step_fraction=step / max(1, config.episode_length - 1),
                parameter_pressure=sum(counts) / config.maximum_branches,
                previous_reward=previous_reward,
                running_reward=running_reward,
                novelty=_novelty(record.descriptors, previous_descriptors),
            )
            normalized = normalizer.apply(state.to(device)).unsqueeze(0)
            raw_genome = torch.tensor(genome, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.inference_mode():
                phenotype_logits, genotype_logits, value, _ = model(
                    normalized, raw_genome
                )
                phenotype_dist = torch.distributions.Categorical(logits=phenotype_logits)
                genotype_dist = torch.distributions.Categorical(logits=genotype_logits)
                phenotype_action = phenotype_dist.sample()  # type: ignore[no-untyped-call]
                genotype_action = genotype_dist.sample()  # type: ignore[no-untyped-call]
                total_log_prob = phenotype_dist.log_prob(  # type: ignore[no-untyped-call]
                    phenotype_action
                ) + genotype_dist.log_prob(  # type: ignore[no-untyped-call]
                    genotype_action
                )
            selected = int(phenotype_action.item())
            reward, counts = _step_reward(
                record, selected, counts, config.maximum_branches
            )
            previous_selection = structural_memory.get(record.analysis_need)
            if previous_selection is not None:
                reward += 0.07 if previous_selection == selected else -0.045
            structural_memory[record.analysis_need] = selected
            genome = update_genome(
                genome, int(genotype_action.item()), config.genome_step
            )
            reward -= 0.018 * sum(abs(value) for value in genome) / len(genome)
            reward -= 0.012 if int(genotype_action.item()) != 0 else 0.0
            rollout.states.append(state)
            rollout.phenotype_actions.append(selected)
            rollout.genotype_actions.append(int(genotype_action.item()))
            rollout.old_log_probabilities.append(float(total_log_prob.item()))
            rollout.rewards.append(reward)
            episode_rewards.append(reward)
            episode_values.append(float(value.item()))
            previous_reward = reward
            running_reward = 0.85 * running_reward + 0.15 * reward
            previous_descriptors = record.descriptors
        advantages = [0.0] * len(episode_rewards)
        gae = 0.0
        for step in reversed(range(len(episode_rewards))):
            next_value = episode_values[step + 1] if step + 1 < len(episode_values) else 0.0
            delta = episode_rewards[step] + config.discount * next_value - episode_values[step]
            gae = delta + config.discount * config.gae_lambda * gae
            advantages[step] = gae
        rollout.advantages.extend(advantages)
        rollout.returns.extend(
            advantages[index] + episode_values[index]
            for index in range(len(episode_rewards))
        )
    return rollout


def train_safe_controller(
    *,
    records: list[TrialRecord],
    phenotype_source: JointActorCritic,
    normalizer: Normalizer,
    seed: int,
    config: ControllerConfig,
    device: torch.device,
) -> tuple[SafeJointActorCritic, dict[str, float]]:
    torch.manual_seed(seed)
    random_state = random.Random(seed)
    model = SafeJointActorCritic(config).to(device)
    model.initialize_phenotype(phenotype_source)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
    )
    recent_rewards: list[float] = []
    recent_genome_actions: list[int] = []
    for _update in range(config.updates):
        rollout = collect_safe_rollout(
            model=model,
            normalizer=normalizer,
            records=records,
            config=config,
            random_state=random_state,
            device=device,
        )
        states_raw = torch.stack(rollout.states).to(device)
        states = normalizer.apply(states_raw)
        genome_start = len(states[0]) - len(EXPERT_KINDS) - 5
        raw_genomes = states_raw[:, genome_start : genome_start + len(EXPERT_KINDS)]
        phenotype_actions = torch.tensor(rollout.phenotype_actions, device=device)
        genotype_actions = torch.tensor(rollout.genotype_actions, device=device)
        old_log_probs = torch.tensor(rollout.old_log_probabilities, device=device)
        advantages = torch.tensor(rollout.advantages, device=device)
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1.0e-6)
        returns = torch.tensor(rollout.returns, device=device)
        indices = torch.arange(states.shape[0], device=device)
        model.train()
        for _epoch in range(config.ppo_epochs):
            shuffled = indices[torch.randperm(indices.numel(), device=device)]
            for offset in range(0, len(indices), config.minibatch_size):
                batch = shuffled[offset : offset + config.minibatch_size]
                phenotype_logits, genotype_logits, values, gates = model(
                    states[batch], raw_genomes[batch]
                )
                phenotype_dist = torch.distributions.Categorical(logits=phenotype_logits)
                genotype_dist = torch.distributions.Categorical(logits=genotype_logits)
                log_probs = phenotype_dist.log_prob(  # type: ignore[no-untyped-call]
                    phenotype_actions[batch]
                ) + genotype_dist.log_prob(  # type: ignore[no-untyped-call]
                    genotype_actions[batch]
                )
                entropy = phenotype_dist.entropy()  # type: ignore[no-untyped-call]
                entropy = entropy + genotype_dist.entropy()  # type: ignore[no-untyped-call]
                ratio = torch.exp(log_probs - old_log_probs[batch])
                unclipped = ratio * advantages[batch]
                clipped = ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
                policy_loss = -torch.minimum(unclipped, clipped * advantages[batch]).mean()
                value_loss = (values - returns[batch]).square().mean()
                gate_cost = gates.mean()
                loss = cast(
                    Tensor,
                    policy_loss
                    + config.value_weight * value_loss
                    - config.entropy_weight * entropy.mean()
                    + 0.008 * gate_cost,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(
                    (parameter for parameter in model.parameters() if parameter.requires_grad),
                    1.0,
                )
                optimizer.step()
        recent_rewards.extend(rollout.rewards)
        recent_genome_actions.extend(rollout.genotype_actions)
        maximum = config.episodes_per_update * config.episode_length * 5
        recent_rewards = recent_rewards[-maximum:]
        recent_genome_actions = recent_genome_actions[-maximum:]
    return model, {
        "mean_recent_reward": float(sum(recent_rewards) / len(recent_rewards)),
        "genome_keep_fraction": float(
            sum(action == 0 for action in recent_genome_actions)
            / len(recent_genome_actions)
        ),
        "training_transitions": float(
            config.updates * config.episodes_per_update * config.episode_length
        ),
    }
