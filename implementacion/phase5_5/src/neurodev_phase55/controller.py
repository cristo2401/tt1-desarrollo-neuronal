"""Actor-critic conjunto: decisiones fenotípicas y actualizaciones de genoma."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from neurodev_phase55.modules import EXPERT_KINDS, ExpertKind
from neurodev_phase55.trial_bank import DESCRIPTOR_NAMES, TrialRecord

STATE_SCALAR_NAMES: tuple[str, ...] = (
    "step_fraction",
    "parameter_pressure",
    "previous_reward",
    "running_reward",
    "descriptor_novelty",
)
STATE_NAMES: tuple[str, ...] = (
    DESCRIPTOR_NAMES
    + tuple(f"estimated_utility_{kind.value}" for kind in EXPERT_KINDS)
    + tuple(f"anatomy_count_{kind.value}" for kind in EXPERT_KINDS)
    + tuple(f"genome_bias_{kind.value}" for kind in EXPERT_KINDS)
    + STATE_SCALAR_NAMES
)
STATE_DIMENSION = len(STATE_NAMES)
GENOTYPE_ACTIONS = 1 + 2 * len(EXPERT_KINDS)
OPTION_NAMES: tuple[str, ...] = (
    "KEEP",
    "COMMIT_SELECTED",
    "DECAY_DOMINANT",
    "ERASE",
    "CONSOLIDATE_SELECTED",
)


class ControllerMode(StrEnum):
    JOINT = "JOINT_RL"
    PHENOTYPE_ONLY = "PHENOTYPE_ONLY_RL"


@dataclass(frozen=True, slots=True)
class ControllerConfig:
    hidden_dimension: int = 128
    genome_logit_strength: float = 1.25
    genome_step: float = 0.18
    maximum_branches: int = 6
    learning_rate: float = 3.0e-4
    discount: float = 0.97
    gae_lambda: float = 0.92
    clip_ratio: float = 0.20
    value_weight: float = 0.55
    entropy_weight: float = 0.015
    updates: int = 140
    episodes_per_update: int = 24
    episode_length: int = 12
    ppo_epochs: int = 4
    minibatch_size: int = 512


@dataclass(frozen=True, slots=True)
class ControllerDecision:
    phenotype_index: int
    genotype_index: int
    value: float
    phenotype_probabilities: tuple[float, ...]
    genotype_probabilities: tuple[float, ...]

    @property
    def phenotype(self) -> ExpertKind:
        return EXPERT_KINDS[self.phenotype_index]


@dataclass(frozen=True, slots=True)
class Normalizer:
    mean: tuple[float, ...]
    standard_deviation: tuple[float, ...]

    def apply(self, state: Tensor) -> Tensor:
        mean = torch.tensor(self.mean, dtype=state.dtype, device=state.device)
        std = torch.tensor(self.standard_deviation, dtype=state.dtype, device=state.device)
        return ((state - mean) / std).clamp(-6.0, 6.0)

    @classmethod
    def fit(cls, states: Tensor) -> Normalizer:
        mean = states.mean(dim=0)
        std = states.std(dim=0).clamp_min(1.0e-4)
        return cls(
            tuple(float(value) for value in mean.tolist()),
            tuple(float(value) for value in std.tolist()),
        )


def make_state(
    *,
    descriptors: tuple[float, ...],
    utilities: tuple[float, ...],
    counts: tuple[int, ...],
    genome: tuple[float, ...],
    step_fraction: float,
    parameter_pressure: float,
    previous_reward: float,
    running_reward: float,
    novelty: float,
) -> Tensor:
    values = (
        descriptors
        + utilities
        + tuple(float(count) / 3.0 for count in counts)
        + genome
        + (
            step_fraction,
            parameter_pressure,
            previous_reward,
            running_reward,
            novelty,
        )
    )
    if len(values) != STATE_DIMENSION:
        raise ValueError("invalid controller state")
    return torch.tensor(values, dtype=torch.float32)


class JointActorCritic(nn.Module):
    def __init__(self, config: ControllerConfig) -> None:
        super().__init__()
        self.config = config
        self.trunk = nn.Sequential(
            nn.Linear(STATE_DIMENSION, config.hidden_dimension),
            nn.LayerNorm(config.hidden_dimension),
            nn.Tanh(),
            nn.Linear(config.hidden_dimension, config.hidden_dimension),
            nn.Tanh(),
        )
        self.phenotype_head = nn.Linear(config.hidden_dimension, len(EXPERT_KINDS))
        self.genotype_head = nn.Linear(config.hidden_dimension, GENOTYPE_ACTIONS)
        self.value_head = nn.Linear(config.hidden_dimension, 1)

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hidden = cast(Tensor, self.trunk(states))
        phenotype_logits = cast(Tensor, self.phenotype_head(hidden))
        genome_start = len(DESCRIPTOR_NAMES) + len(EXPERT_KINDS) * 2
        genome = states[..., genome_start : genome_start + len(EXPERT_KINDS)]
        phenotype_logits = phenotype_logits + self.config.genome_logit_strength * genome
        genotype_logits = cast(Tensor, self.genotype_head(hidden))
        values = cast(Tensor, self.value_head(hidden).squeeze(-1))
        return phenotype_logits, genotype_logits, values


class SafeJointActorCritic(nn.Module):
    """Actor genotipico residual sobre una politica fenotipica fuerte congelada."""

    def __init__(self, config: ControllerConfig) -> None:
        super().__init__()
        self.config = config
        self.trunk = nn.Sequential(
            nn.Linear(STATE_DIMENSION, config.hidden_dimension),
            nn.LayerNorm(config.hidden_dimension),
            nn.Tanh(),
            nn.Linear(config.hidden_dimension, config.hidden_dimension),
            nn.Tanh(),
        )
        self.phenotype_head = nn.Linear(config.hidden_dimension, len(EXPERT_KINDS))
        self.genotype_head = nn.Linear(config.hidden_dimension, GENOTYPE_ACTIONS)
        self.genome_gate = nn.Linear(config.hidden_dimension, len(EXPERT_KINDS))
        self.value_head = nn.Linear(config.hidden_dimension, 1)
        with torch.no_grad():
            self.genotype_head.weight.zero_()
            self.genotype_head.bias.zero_()
            self.genotype_head.bias[0] = 1.0
            self.genome_gate.weight.zero_()
            self.genome_gate.bias.fill_(-2.0)

    def initialize_phenotype(self, source: JointActorCritic) -> None:
        self.trunk.load_state_dict(source.trunk.state_dict())
        self.phenotype_head.load_state_dict(source.phenotype_head.state_dict())
        self.value_head.load_state_dict(source.value_head.state_dict())
        for parameter in self.trunk.parameters():
            parameter.requires_grad_(False)
        for parameter in self.phenotype_head.parameters():
            parameter.requires_grad_(False)

    def forward(
        self, normalized_states: Tensor, raw_genomes: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        hidden = cast(Tensor, self.trunk(normalized_states))
        phenotype_logits = cast(Tensor, self.phenotype_head(hidden))
        gates = torch.sigmoid(self.genome_gate(hidden))
        phenotype_logits = (
            phenotype_logits
            + self.config.genome_logit_strength * gates * raw_genomes.clamp(-1.0, 1.0)
        )
        genotype_logits = cast(Tensor, self.genotype_head(hidden))
        values = cast(Tensor, self.value_head(hidden).squeeze(-1))
        return phenotype_logits, genotype_logits, values, gates


class OptionJointActorCritic(nn.Module):
    """Actor rapido congelado y actor genetico recurrente de opciones temporales."""

    def __init__(self, config: ControllerConfig) -> None:
        super().__init__()
        self.config = config
        dimension = config.hidden_dimension
        self.trunk = nn.Sequential(
            nn.Linear(STATE_DIMENSION, dimension),
            nn.LayerNorm(dimension),
            nn.Tanh(),
            nn.Linear(dimension, dimension),
            nn.Tanh(),
        )
        self.phenotype_head = nn.Linear(dimension, len(EXPERT_KINDS))
        self.slow_memory = nn.GRUCell(dimension, dimension)
        self.option_head = nn.Linear(dimension * 2, len(OPTION_NAMES))
        self.genome_gate = nn.Linear(dimension * 2, len(EXPERT_KINDS))
        self.value_head = nn.Linear(dimension * 2, 1)
        with torch.no_grad():
            self.option_head.weight.zero_()
            self.option_head.bias.zero_()
            self.option_head.bias[0] = 0.5
            self.genome_gate.weight.zero_()
            self.genome_gate.bias.fill_(-1.6)

    def initialize_phenotype(self, source: JointActorCritic) -> None:
        self.trunk.load_state_dict(source.trunk.state_dict())
        self.phenotype_head.load_state_dict(source.phenotype_head.state_dict())
        for parameter in self.trunk.parameters():
            parameter.requires_grad_(False)
        for parameter in self.phenotype_head.parameters():
            parameter.requires_grad_(False)

    def forward(
        self,
        normalized_states: Tensor,
        raw_genomes: Tensor,
        recurrent_state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        fast = cast(Tensor, self.trunk(normalized_states))
        next_recurrent = cast(Tensor, self.slow_memory(fast, recurrent_state))
        joined = torch.cat((fast, next_recurrent), dim=-1)
        gates = torch.sigmoid(self.genome_gate(joined))
        phenotype_logits = cast(Tensor, self.phenotype_head(fast))
        phenotype_logits = (
            phenotype_logits
            + self.config.genome_logit_strength * gates * raw_genomes.clamp(-1.0, 1.0)
        )
        option_logits = cast(Tensor, self.option_head(joined))
        values = cast(Tensor, self.value_head(joined).squeeze(-1))
        return phenotype_logits, option_logits, values, gates, next_recurrent


def update_genome(
    genome: tuple[float, ...], action: int, step: float
) -> tuple[float, ...]:
    if action < 0 or action >= GENOTYPE_ACTIONS:
        raise ValueError("invalid genotype action")
    updated = list(genome)
    if action > 0:
        direction = 1.0 if action <= len(EXPERT_KINDS) else -1.0
        index = (action - 1) % len(EXPERT_KINDS)
        updated[index] = max(-1.0, min(1.0, updated[index] + direction * step))
    return tuple(updated)


def apply_genome_option(
    genome: tuple[float, ...],
    phenotype_index: int,
    option_index: int,
    step: float,
) -> tuple[float, ...]:
    if option_index < 0 or option_index >= len(OPTION_NAMES):
        raise ValueError("invalid genetic option")
    updated = list(genome)
    if option_index == 1:
        updated = [value * 0.98 for value in updated]
        updated[phenotype_index] += step
    elif option_index == 2:
        dominant = max(range(len(updated)), key=lambda index: abs(updated[index]))
        magnitude = max(0.0, abs(updated[dominant]) - step)
        updated[dominant] = magnitude if updated[dominant] >= 0 else -magnitude
    elif option_index == 3:
        updated = [value * 0.50 for value in updated]
    elif option_index == 4:
        updated = [value * 0.88 for value in updated]
        updated[phenotype_index] += 1.5 * step
    return tuple(max(-1.0, min(1.0, value)) for value in updated)


class FrozenController:
    def __init__(
        self,
        model: JointActorCritic,
        normalizer: Normalizer,
        mode: ControllerMode,
        device: torch.device,
    ) -> None:
        self.model = model.to(device).eval()
        self.normalizer = normalizer
        self.mode = mode
        self.device = device
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def decide(self, state: Tensor, *, deterministic: bool = True) -> ControllerDecision:
        normalized = self.normalizer.apply(state.to(self.device)).unsqueeze(0)
        with torch.inference_mode():
            phenotype_logits, genotype_logits, value = self.model(normalized)
            phenotype_distribution = torch.distributions.Categorical(logits=phenotype_logits)
            genotype_distribution = torch.distributions.Categorical(logits=genotype_logits)
            phenotype = (
                phenotype_logits.argmax(dim=-1)
                if deterministic
                else phenotype_distribution.sample()  # type: ignore[no-untyped-call]
            )
            if self.mode is ControllerMode.JOINT:
                genotype = (
                    genotype_logits.argmax(dim=-1)
                    if deterministic
                    else genotype_distribution.sample()  # type: ignore[no-untyped-call]
                )
            else:
                genotype = torch.zeros_like(phenotype)
        return ControllerDecision(
            int(phenotype.item()),
            int(genotype.item()),
            float(value.item()),
            tuple(float(item) for item in phenotype_distribution.probs[0].cpu().tolist()),
            tuple(float(item) for item in genotype_distribution.probs[0].cpu().tolist()),
        )


class SafeFrozenController:
    def __init__(
        self,
        model: SafeJointActorCritic,
        normalizer: Normalizer,
        device: torch.device,
    ) -> None:
        self.model = model.to(device).eval()
        self.normalizer = normalizer
        self.mode = ControllerMode.JOINT
        self.device = device
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def decide(self, state: Tensor, *, deterministic: bool = True) -> ControllerDecision:
        raw = state.to(self.device)
        genome_start = len(DESCRIPTOR_NAMES) + len(EXPERT_KINDS) * 2
        raw_genome = raw[genome_start : genome_start + len(EXPERT_KINDS)].unsqueeze(0)
        normalized = self.normalizer.apply(raw).unsqueeze(0)
        with torch.inference_mode():
            phenotype_logits, genotype_logits, value, _ = self.model(
                normalized, raw_genome
            )
            phenotype_distribution = torch.distributions.Categorical(logits=phenotype_logits)
            genotype_distribution = torch.distributions.Categorical(logits=genotype_logits)
            phenotype = (
                phenotype_logits.argmax(dim=-1)
                if deterministic
                else phenotype_distribution.sample()  # type: ignore[no-untyped-call]
            )
            genotype = (
                genotype_logits.argmax(dim=-1)
                if deterministic
                else genotype_distribution.sample()  # type: ignore[no-untyped-call]
            )
        return ControllerDecision(
            int(phenotype.item()),
            int(genotype.item()),
            float(value.item()),
            tuple(float(item) for item in phenotype_distribution.probs[0].cpu().tolist()),
            tuple(float(item) for item in genotype_distribution.probs[0].cpu().tolist()),
        )


class OptionFrozenController:
    def __init__(
        self,
        model: OptionJointActorCritic,
        normalizer: Normalizer,
        device: torch.device,
    ) -> None:
        self.model = model.to(device).eval()
        self.normalizer = normalizer
        self.mode = ControllerMode.JOINT
        self.device = device
        self.recurrent_state = torch.zeros(
            1, model.config.hidden_dimension, device=device
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def reset_memory(self) -> None:
        self.recurrent_state.zero_()

    def decide(self, state: Tensor, *, deterministic: bool = True) -> ControllerDecision:
        return self.decide_with_memory(
            state, deterministic=deterministic, update_memory=True
        )

    def decide_with_memory(
        self,
        state: Tensor,
        *,
        deterministic: bool = True,
        update_memory: bool,
    ) -> ControllerDecision:
        raw = state.to(self.device)
        genome_start = len(DESCRIPTOR_NAMES) + len(EXPERT_KINDS) * 2
        raw_genome = raw[genome_start : genome_start + len(EXPERT_KINDS)].unsqueeze(0)
        normalized = self.normalizer.apply(raw).unsqueeze(0)
        with torch.inference_mode():
            phenotype_logits, option_logits, value, _, next_memory = self.model(
                normalized, raw_genome, self.recurrent_state
            )
            phenotype_distribution = torch.distributions.Categorical(logits=phenotype_logits)
            option_distribution = torch.distributions.Categorical(logits=option_logits)
            phenotype = (
                phenotype_logits.argmax(dim=-1)
                if deterministic
                else phenotype_distribution.sample()  # type: ignore[no-untyped-call]
            )
            option = (
                option_logits.argmax(dim=-1)
                if deterministic
                else option_distribution.sample()  # type: ignore[no-untyped-call]
            )
            if update_memory:
                self.recurrent_state.copy_(next_memory)
        return ControllerDecision(
            int(phenotype.item()),
            int(option.item()),
            float(value.item()),
            tuple(float(item) for item in phenotype_distribution.probs[0].cpu().tolist()),
            tuple(float(item) for item in option_distribution.probs[0].cpu().tolist()),
        )

    def apply_genome(
        self, genome: tuple[float, ...], decision: ControllerDecision
    ) -> tuple[float, ...]:
        return apply_genome_option(
            genome,
            decision.phenotype_index,
            decision.genotype_index,
            self.model.config.genome_step,
        )


@dataclass(frozen=True, slots=True)
class ControllerArtifact:
    mode: str
    seed: int
    config: dict[str, Any]
    normalizer: dict[str, tuple[float, ...]]
    state_names: tuple[str, ...]
    training_summary: dict[str, float]


def save_controller(
    path: Path,
    *,
    model: JointActorCritic,
    normalizer: Normalizer,
    mode: ControllerMode,
    seed: int,
    summary: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = ControllerArtifact(
        mode.value,
        seed,
        asdict(model.config),
        asdict(normalizer),
        STATE_NAMES,
        summary,
    )
    torch.save(
        {
            "metadata": {**asdict(artifact), "architecture": "joint_v1"},
            "state_dict": model.state_dict(),
        },
        path,
    )
    path.with_suffix(".json").write_text(
        json.dumps(asdict(artifact), indent=2, sort_keys=True), encoding="utf-8"
    )


def save_safe_controller(
    path: Path,
    *,
    model: SafeJointActorCritic,
    normalizer: Normalizer,
    seed: int,
    summary: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "architecture": "safe_joint_v2",
        "mode": ControllerMode.JOINT.value,
        "seed": seed,
        "config": asdict(model.config),
        "normalizer": asdict(normalizer),
        "state_names": STATE_NAMES,
        "training_summary": summary,
    }
    torch.save({"metadata": metadata, "state_dict": model.state_dict()}, path)
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def save_option_controller(
    path: Path,
    *,
    model: OptionJointActorCritic,
    normalizer: Normalizer,
    seed: int,
    summary: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "architecture": "option_joint_v3",
        "mode": ControllerMode.JOINT.value,
        "seed": seed,
        "config": asdict(model.config),
        "normalizer": asdict(normalizer),
        "state_names": STATE_NAMES,
        "option_names": OPTION_NAMES,
        "training_summary": summary,
    }
    torch.save({"metadata": metadata, "state_dict": model.state_dict()}, path)
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_controller(
    path: Path, device: torch.device
) -> FrozenController | SafeFrozenController | OptionFrozenController:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    metadata = raw["metadata"]
    config = ControllerConfig(**metadata["config"])
    normalizer = Normalizer(
        tuple(metadata["normalizer"]["mean"]),
        tuple(metadata["normalizer"]["standard_deviation"]),
    )
    if metadata.get("architecture") == "safe_joint_v2":
        safe_model = SafeJointActorCritic(config)
        safe_model.load_state_dict(raw["state_dict"])
        return SafeFrozenController(safe_model, normalizer, device)
    if metadata.get("architecture") == "option_joint_v3":
        option_model = OptionJointActorCritic(config)
        option_model.load_state_dict(raw["state_dict"])
        return OptionFrozenController(option_model, normalizer, device)
    model = JointActorCritic(config)
    model.load_state_dict(raw["state_dict"])
    return FrozenController(model, normalizer, ControllerMode(metadata["mode"]), device)


def estimate_utilities(
    descriptors: tuple[float, ...],
    reference_records: list[TrialRecord],
    *,
    neighbours: int = 5,
) -> tuple[float, ...]:
    if not reference_records:
        raise ValueError("reference bank cannot be empty")
    matrix = np.asarray([record.descriptors for record in reference_records], dtype=np.float64)
    query = np.asarray(descriptors, dtype=np.float64)
    scale = matrix.std(axis=0) + 1.0e-6
    distances = np.square((matrix - query) / scale).mean(axis=1)
    selected = np.argsort(distances)[: min(neighbours, len(reference_records))]
    weights = 1.0 / (np.sqrt(distances[selected]) + 0.05)
    utilities = np.asarray(
        [reference_records[int(index)].utility_vector() for index in selected],
        dtype=np.float64,
    )
    estimate = (utilities * weights[:, None]).sum(axis=0) / weights.sum()
    return tuple(float(value) for value in estimate.tolist())
