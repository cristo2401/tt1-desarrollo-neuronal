"""Real online-RL ecology pilot for CartPole and Acrobot.

The inner DQN alone selects environment actions.  The optional recurrent PPO is
an outer, slow structural controller: it sees detached, task-agnostic telemetry
and can only change an :class:`ImplantationPlan`.  Every environment exposure is
in the INTERNAL_DEVELOPMENT seed namespace; this module has no validation/test
API and never creates a stored action-imitation stream.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol, cast, runtime_checkable

import torch
from neurodev_phase5sol.primitives import PrimitiveLayout
from torch import Tensor, nn
from torch.nn import functional

from .contracts import MODEL_DIMENSION, SkillABI, SkillKind
from .controller import DEFAULT_OPTIONS, DetachedObservation, OptionKind
from .ecology import (
    RL_INTERNAL_DEVELOPMENT_SEED_OFFSET,
    EcologyExposure,
    EcologyFamily,
    FreshEcologyInterface,
    RLEnvironmentProtocol,
    RLEnvironmentSpec,
    audit_rl_spec,
    make_fresh_interface,
    reference_rl_specs,
)
from .genome import HeritableManifest, LearnedGenome
from .meta_controller import (
    ConstraintCosts,
    FactualPPOStep,
    FactualRollout,
    MaskedRecurrentPPO,
)
from .phenotype import ImplantationPlan
from .regulatory_dna import LayoutProgram, RegulatoryDNA
from .transactions import state_sha256

RL_ECOLOGY_RUN_SCHEMA: Final = "phase5-sol1-real-rl-ecology-pilot-v1"
RL_ECOLOGY_PAIR_SCHEMA: Final = "phase5-sol1-real-rl-ecology-paired-v1"
RL_ECOLOGY_ARTIFACT_STATUS: Final = "INTERNAL_DEVELOPMENT_RETROSPECTIVE_ONLY"
TELEMETRY_FEATURES: Final = (
    "dqn_loss",
    "ema_reward",
    "epsilon",
    "interaction_fraction",
    "plan_fraction",
    "replay_fraction",
    "reward_slope",
    "td_error",
    "update_fraction",
)


class RLEcologyCondition(StrEnum):
    NO_PRIMITIVES = "NO_PRIMITIVES"
    FIXED_REGULATORY_DNA = "FIXED_REGULATORY_DNA"
    PPO_STRUCTURAL = "PPO_STRUCTURAL"
    ALL_COMPATIBLE = "ALL_COMPATIBLE"


class RLInheritanceCondition(StrEnum):
    FULL = "FULL"
    RESET = "RESET"


@runtime_checkable
class EnvironmentFactory(Protocol):
    def __call__(self) -> RLEnvironmentProtocol: ...


JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


def _json_primitive(value: object, *, label: str = "artifact") -> JsonValue:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        output: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{label} contains a non-string key")
            output[key] = _json_primitive(item, label=label)
        return output
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_primitive(item, label=label) for item in value]
    raise TypeError(f"{label} contains non-JSON value {type(value).__name__}")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        _json_primitive(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(value: str, label: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be a lowercase SHA256")


@dataclass(frozen=True, slots=True)
class RLEcologyPilotConfig:
    environment_steps_per_life: int = 512
    evaluation_steps_per_life: int = 128
    replay_capacity: int = 1024
    replay_batch_size: int = 32
    learning_starts: int = 64
    dqn_update_interval: int = 4
    gradient_updates_per_interval: int = 1
    target_sync_interval: int = 64
    discount: float = 0.99
    learning_rate: float = 3e-4
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 384
    maximum_gradient_norm: float = 2.0
    structural_decision_interval: int = 128
    maximum_plan_skills: int = 3
    ppo_hidden_dimension: int = 24
    ppo_learning_rate: float = 3e-4
    ppo_epochs: int = 2
    ppo_minibatch_lives: int = 1
    ppo_minimum_rollout_decisions: int = 3
    device: str = "cpu"

    def __post_init__(self) -> None:
        positive_integers = (
            self.environment_steps_per_life,
            self.evaluation_steps_per_life,
            self.replay_capacity,
            self.replay_batch_size,
            self.learning_starts,
            self.dqn_update_interval,
            self.gradient_updates_per_interval,
            self.target_sync_interval,
            self.epsilon_decay_steps,
            self.structural_decision_interval,
            self.maximum_plan_skills,
            self.ppo_hidden_dimension,
            self.ppo_epochs,
            self.ppo_minibatch_lives,
            self.ppo_minimum_rollout_decisions,
        )
        if any(isinstance(value, bool) or value < 1 for value in positive_integers):
            raise ValueError("RL ecology integer schedules must be positive")
        if self.replay_batch_size > self.learning_starts:
            raise ValueError("DQN learning_starts must fill at least one replay batch")
        if self.learning_starts > self.replay_capacity:
            raise ValueError("DQN learning_starts exceeds replay capacity")
        if self.maximum_plan_skills > len(SkillKind) - 1:
            raise ValueError("structural plan exceeds the non-identity resident bank")
        positive_floats = (
            self.learning_rate,
            self.maximum_gradient_norm,
            self.ppo_learning_rate,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive_floats):
            raise ValueError("RL ecology optimization scales must be finite and positive")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("DQN discount must lie in (0, 1]")
        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError("DQN epsilon schedule is invalid")
        if not self.device:
            raise ValueError("RL ecology device cannot be empty")

    @property
    def expected_dqn_updates_per_life(self) -> int:
        opportunities = sum(
            1
            for completed_steps in range(1, self.environment_steps_per_life + 1)
            if completed_steps >= self.learning_starts
            and completed_steps % self.dqn_update_interval == 0
        )
        return opportunities * self.gradient_updates_per_interval

    @property
    def expected_structural_decisions_per_life(self) -> int:
        return math.ceil(self.environment_steps_per_life / self.structural_decision_interval)

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "environment_steps_per_life": self.environment_steps_per_life,
            "evaluation_steps_per_life": self.evaluation_steps_per_life,
            "replay_capacity": self.replay_capacity,
            "replay_batch_size": self.replay_batch_size,
            "learning_starts": self.learning_starts,
            "dqn_update_interval": self.dqn_update_interval,
            "gradient_updates_per_interval": self.gradient_updates_per_interval,
            "target_sync_interval": self.target_sync_interval,
            "discount": self.discount,
            "learning_rate": self.learning_rate,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay_steps": self.epsilon_decay_steps,
            "maximum_gradient_norm": self.maximum_gradient_norm,
            "structural_decision_interval": self.structural_decision_interval,
            "maximum_plan_skills": self.maximum_plan_skills,
            "ppo_hidden_dimension": self.ppo_hidden_dimension,
            "ppo_learning_rate": self.ppo_learning_rate,
            "ppo_epochs": self.ppo_epochs,
            "ppo_minibatch_lives": self.ppo_minibatch_lives,
            "ppo_minimum_rollout_decisions": self.ppo_minimum_rollout_decisions,
            "device": self.device,
            "expected_dqn_updates_per_life": self.expected_dqn_updates_per_life,
            "expected_structural_decisions_per_life": (
                self.expected_structural_decisions_per_life
            ),
        }


@dataclass(frozen=True, slots=True)
class RLEcologyPilotArtifact:
    payload: dict[str, JsonValue]
    artifact_sha256: str

    def __post_init__(self) -> None:
        _validate_sha256(self.artifact_sha256, "RL ecology artifact")
        if _canonical_sha256(self.payload) != self.artifact_sha256:
            raise ValueError("RL ecology artifact hash mismatch")
        _json_primitive(self.payload)

    @classmethod
    def create(cls, payload: Mapping[str, object]) -> RLEcologyPilotArtifact:
        primitive = _json_primitive(payload)
        if not isinstance(primitive, dict):
            raise TypeError("RL ecology artifact root must be an object")
        return cls(primitive, _canonical_sha256(primitive))

    def to_dict(self) -> dict[str, JsonValue]:
        return {**copy.deepcopy(self.payload), "artifact_sha256": self.artifact_sha256}


@dataclass(frozen=True, slots=True)
class _Representation:
    values: Tensor
    valid: Tensor | None

    def __post_init__(self) -> None:
        if self.values.ndim not in {1, 2} or not self.values.is_floating_point():
            raise ValueError("RL representation must be flat state or token sequence")
        if not bool(torch.isfinite(self.values).all()):
            raise ValueError("RL representation must be finite")
        if self.valid is not None:
            if self.values.ndim != 2 or self.valid.shape != self.values.shape[:1]:
                raise ValueError("RL sequence validity does not align with tokens")
            if self.valid.dtype is not torch.bool or not bool(self.valid.any()):
                raise ValueError("RL sequence validity must contain a legal token")
            object.__setattr__(self, "valid", self.valid.detach().cpu().clone())
        object.__setattr__(self, "values", self.values.detach().cpu().clone())


@dataclass(frozen=True, slots=True)
class _ReplayTransition:
    observation: _Representation
    action: int
    reward: float
    next_observation: _Representation
    terminal: bool


class _ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._records: list[_ReplayTransition] = []
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._records)

    def add(self, transition: _ReplayTransition) -> None:
        if len(self._records) < self.capacity:
            self._records.append(transition)
        else:
            self._records[self._cursor] = transition
        self._cursor = (self._cursor + 1) % self.capacity

    def sample(
        self, batch_size: int, *, generator: torch.Generator
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor | None, Tensor]:
        if len(self._records) < batch_size:
            raise RuntimeError("replay does not contain a complete DQN batch")
        indices = torch.randperm(len(self._records), generator=generator)[:batch_size].tolist()
        selected = [self._records[index] for index in indices]
        observations = torch.stack([item.observation.values for item in selected])
        next_observations = torch.stack([item.next_observation.values for item in selected])
        valid = self._stack_valid([item.observation.valid for item in selected])
        next_valid = self._stack_valid([item.next_observation.valid for item in selected])
        actions = torch.tensor([item.action for item in selected], dtype=torch.long)
        rewards = torch.tensor([item.reward for item in selected], dtype=torch.float32)
        terminals = torch.tensor([item.terminal for item in selected], dtype=torch.bool)
        packed = torch.stack((rewards, terminals.to(torch.float32)), dim=1)
        return observations, valid, actions, next_observations, next_valid, packed

    @staticmethod
    def _stack_valid(values: Sequence[Tensor | None]) -> Tensor | None:
        if all(item is None for item in values):
            return None
        if any(item is None for item in values):
            raise RuntimeError("replay mixed incompatible representation kinds")
        return torch.stack([cast(Tensor, item) for item in values])

    @property
    def resident_bytes(self) -> int:
        total = 0
        for record in self._records:
            tensors = [record.observation.values, record.next_observation.values]
            if record.observation.valid is not None:
                tensors.append(record.observation.valid)
            if record.next_observation.valid is not None:
                tensors.append(record.next_observation.valid)
            total += sum(item.numel() * item.element_size() for item in tensors)
            total += 8 + 8 + 1
        return total


class _ObservationHistory:
    def __init__(self, spec: RLEnvironmentSpec) -> None:
        self.spec = spec
        self._history: list[Tensor] = []

    def reset(self, observation: Tensor) -> _Representation:
        self._history = [observation.detach().cpu().clone()]
        return self.current()

    def append(self, observation: Tensor) -> _Representation:
        self._history.append(observation.detach().cpu().clone())
        self._history = self._history[-8:]
        return self.current()

    def current(self) -> _Representation:
        if not self._history:
            raise RuntimeError("observation history is empty")
        if self.spec.family is EcologyFamily.CARTPOLE:
            return _Representation(self._history[-1], None)
        values = torch.zeros((8, self.spec.observation_dimension), dtype=torch.float32)
        valid = torch.zeros(8, dtype=torch.bool)
        start = 8 - len(self._history)
        values[start:] = torch.stack(self._history)
        valid[start:] = True
        return _Representation(values, valid)


class _FreshRLQNetwork(nn.Module):
    """Learned genome plus a per-life body, sensory adapter and action head."""

    def __init__(
        self,
        *,
        genome: LearnedGenome,
        interface: FreshEcologyInterface,
        bottleneck_dimension: int = 16,
    ) -> None:
        super().__init__()
        self.genome = genome
        self.interface = interface
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.down = nn.Linear(MODEL_DIMENSION, bottleneck_dimension)
        self.up = nn.Linear(bottleneck_dimension, MODEL_DIMENSION)

    def forward(
        self,
        observations: Tensor,
        valid: Tensor | None,
        plan: ImplantationPlan,
    ) -> Tensor:
        batch = self.interface.encode(observations, valid)
        self.genome.dna.assert_plan(plan.skills, batch)
        token_mask = batch.valid.unsqueeze(-1)
        delta = self.up(functional.silu(self.down(self.norm(batch.values))))
        working = batch.with_values(torch.where(token_mask, batch.values + delta, batch.values))
        for kind in plan.skills:
            expression = self.genome.express(kind, working)
            working = working.with_values(
                torch.where(
                    token_mask,
                    working.values + expression.expressed_delta,
                    working.values,
                )
            )
        return self.interface.readout(working.values, working.valid)


@dataclass(slots=True)
class _LineageState:
    genome_state: dict[str, Tensor]
    genome_manifest: HeritableManifest
    regulatory_dna: RegulatoryDNA
    ppo_heritable_state: Mapping[str, object] | None
    ppo_heritable_sha256: str | None


@dataclass(slots=True)
class _PendingStructuralDecision:
    observation: DetachedObservation
    legal_actions: Tensor
    deployed_action: OptionKind
    behavior_log_probability: float
    maximum_episode_steps: int
    duration: int = 0
    environment_reward_sum: float = 0.0
    completed_episode_return_sum: float = 0.0
    completed_episodes: int = 0
    absolute_td_error_sum: float = 0.0
    td_error_measurements: int = 0
    terminated_episodes: int = 0
    truncated_episodes: int = 0
    damage: float = 0.0
    compute: float = 0.0
    churn: float = 0.0


def _derive_internal_seed(base_seed: int, label: str, life_index: int) -> int:
    if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
        raise ValueError("RL ecology seed must be a non-negative integer")
    payload = f"phase5-sol1-rl-internal-development-v1|{base_seed}|{life_index}|{label}"
    available = (2**31 - 1) - RL_INTERNAL_DEVELOPMENT_SEED_OFFSET
    return RL_INTERNAL_DEVELOPMENT_SEED_OFFSET + (
        int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % available
    )


def _advance_internal_seed(namespace_seed: int, index: int) -> int:
    if namespace_seed < RL_INTERNAL_DEVELOPMENT_SEED_OFFSET or index < 0:
        raise ValueError("internal-development episode seed is invalid")
    available = (2**31 - 1) - RL_INTERNAL_DEVELOPMENT_SEED_OFFSET
    return RL_INTERNAL_DEVELOPMENT_SEED_OFFSET + (
        (namespace_seed - RL_INTERNAL_DEVELOPMENT_SEED_OFFSET + index) % available
    )


def counterbalanced_rl_order(seed: int) -> tuple[EcologyFamily, EcologyFamily]:
    """Return the deterministic two-period Williams counterbalance."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("counterbalance seed must be a non-negative integer")
    canonical: tuple[EcologyFamily, EcologyFamily] = (
        EcologyFamily.CARTPOLE,
        EcologyFamily.ACROBOT,
    )
    return canonical if seed % 2 == 0 else (canonical[1], canonical[0])


def default_gymnasium_environment_factories() -> dict[EcologyFamily, EnvironmentFactory]:
    """Create lazy Gymnasium factories without instantiating or stepping an environment."""

    try:
        import gymnasium
    except ImportError as error:  # pragma: no cover - declared project dependency.
        raise RuntimeError("gymnasium is required for the real RL ecology") from error
    return {
        spec.family: cast(
            EnvironmentFactory,
            lambda environment_id=spec.environment_id: gymnasium.make(environment_id),
        )
        for spec in reference_rl_specs()
    }


def _observation_tensor(value: object, expected_dimension: int) -> Tensor:
    try:
        tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu().flatten()
    except (TypeError, ValueError, RuntimeError) as error:
        raise TypeError("environment observation is not a numeric vector") from error
    if tensor.shape != (expected_dimension,) or not bool(torch.isfinite(tensor).all()):
        raise ValueError("environment observation violates its pinned RL specification")
    return tensor


def _compatible_skills(spec: RLEnvironmentSpec) -> tuple[SkillKind, ...]:
    abi = SkillABI.reference()
    return tuple(
        kind
        for kind in SkillKind
        if kind is not SkillKind.IDENTITY and spec.layout in abi.descriptor(kind).allowed_layouts
    )


def _initial_plan(
    condition: RLEcologyCondition,
    regulatory_dna: RegulatoryDNA,
    spec: RLEnvironmentSpec,
    maximum_plan_skills: int,
) -> ImplantationPlan:
    if condition is RLEcologyCondition.NO_PRIMITIVES:
        return ImplantationPlan()
    if condition is RLEcologyCondition.FIXED_REGULATORY_DNA:
        return ImplantationPlan(
            regulatory_dna.program(spec.layout).skills[:maximum_plan_skills]
        )
    if condition is RLEcologyCondition.ALL_COMPATIBLE:
        return ImplantationPlan(_compatible_skills(spec)[:maximum_plan_skills])
    return ImplantationPlan(
        regulatory_dna.program(spec.layout).skills[:maximum_plan_skills]
    )


def _legal_options(
    plan: ImplantationPlan,
    previous: ImplantationPlan,
    compatible: tuple[SkillKind, ...],
    maximum_plan_skills: int,
) -> Tensor:
    legal = torch.zeros(len(DEFAULT_OPTIONS), dtype=torch.bool)
    legal[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = True
    if plan.skills:
        for option in (OptionKind.DORMANT, OptionKind.PRUNE):
            legal[DEFAULT_OPTIONS.index(option)] = True
    if len(plan.skills) < maximum_plan_skills and any(
        skill not in plan.skills for skill in compatible
    ):
        legal[DEFAULT_OPTIONS.index(OptionKind.EXPRESS)] = True
    if previous != plan:
        legal[DEFAULT_OPTIONS.index(OptionKind.ROLLBACK)] = True
    return legal


def _deploy_structural_option(
    option: OptionKind,
    plan: ImplantationPlan,
    previous: ImplantationPlan,
    compatible: tuple[SkillKind, ...],
    maximum_plan_skills: int,
) -> tuple[ImplantationPlan, ImplantationPlan]:
    if option in {OptionKind.REUSE, OptionKind.MATURE, OptionKind.PROTECT}:
        raise ValueError("RL structural aliases without state semantics must remain masked")
    candidate = plan
    if option is OptionKind.DORMANT:
        candidate = ImplantationPlan()
    elif option is OptionKind.EXPRESS and len(plan.skills) < maximum_plan_skills:
        missing = tuple(skill for skill in compatible if skill not in plan.skills)
        if missing:
            candidate = ImplantationPlan((*plan.skills, missing[0]))
    elif option is OptionKind.PRUNE and plan.skills:
        candidate = ImplantationPlan(plan.skills[:-1])
    elif option is OptionKind.ROLLBACK:
        candidate = previous
    if candidate == plan:
        return plan, previous
    return candidate, plan


def _telemetry_observation(
    *,
    last_loss: float,
    last_td_error: float,
    ema_reward: float,
    reward_slope: float,
    epsilon: float,
    completed_steps: int,
    config: RLEcologyPilotConfig,
    replay_size: int,
    plan: ImplantationPlan,
    updates: int,
    device: torch.device,
) -> DetachedObservation:
    del epsilon, completed_steps, replay_size, updates
    observation = DetachedObservation.from_mapping(
        {
            "dqn_loss": last_loss,
            "ema_reward": ema_reward,
            "epsilon": 0.0,
            "interaction_fraction": 0.0,
            "plan_fraction": len(plan.skills) / max(1, config.maximum_plan_skills),
            "replay_fraction": 0.0,
            "reward_slope": reward_slope,
            "td_error": last_td_error,
            "update_fraction": 0.0,
        },
        device=device,
    )
    if observation.feature_names != TELEMETRY_FEATURES:
        raise RuntimeError("RL structural telemetry schema drifted")
    return observation


def _epsilon(config: RLEcologyPilotConfig, completed_steps: int) -> float:
    fraction = min(1.0, completed_steps / config.epsilon_decay_steps)
    return config.epsilon_start + fraction * (config.epsilon_end - config.epsilon_start)


def _batch_to_device(
    observations: Tensor,
    valid: Tensor | None,
    device: torch.device,
) -> tuple[Tensor, Tensor | None]:
    return observations.to(device), None if valid is None else valid.to(device)


def _select_dqn_action(
    network: _FreshRLQNetwork,
    representation: _Representation,
    plan: ImplantationPlan,
    *,
    action_count: int,
    epsilon: float,
    generator: torch.Generator,
    device: torch.device,
) -> int:
    if float(torch.rand((), generator=generator).item()) < epsilon:
        return int(torch.randint(action_count, (1,), generator=generator).item())
    observations = representation.values.unsqueeze(0).to(device)
    valid = None if representation.valid is None else representation.valid.unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = network(observations, valid, plan)
    return int(q_values.argmax(dim=1).item())


def _dqn_update(
    online: _FreshRLQNetwork,
    target: _FreshRLQNetwork,
    optimizer: torch.optim.Optimizer,
    replay: _ReplayBuffer,
    plan: ImplantationPlan,
    *,
    config: RLEcologyPilotConfig,
    replay_generator: torch.Generator,
    device: torch.device,
) -> tuple[float, float, float]:
    observations, valid, actions, next_observations, next_valid, packed = replay.sample(
        config.replay_batch_size, generator=replay_generator
    )
    observations, valid = _batch_to_device(observations, valid, device)
    next_observations, next_valid = _batch_to_device(next_observations, next_valid, device)
    actions = actions.to(device)
    rewards = packed[:, 0].to(device)
    terminals = packed[:, 1].to(device)
    predicted = online(observations, valid, plan).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_values = target(next_observations, next_valid, plan).max(dim=1).values
        expected = rewards + config.discount * (1.0 - terminals) * next_values
    td_error = expected - predicted
    loss = functional.smooth_l1_loss(predicted, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()  # type: ignore[no-untyped-call]
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        online.parameters(), config.maximum_gradient_norm
    )
    optimizer.step()
    return (
        float(loss.detach().cpu().item()),
        float(td_error.detach().abs().mean().cpu().item()),
        float(torch.as_tensor(gradient_norm).detach().cpu().item()),
    )


def _commit_plan_to_dna(
    dna: RegulatoryDNA,
    layout: PrimitiveLayout,
    plan: ImplantationPlan,
) -> RegulatoryDNA:
    programs = tuple(
        LayoutProgram(item.layout, plan.skills if item.layout is layout else item.skills)
        for item in dna.programs
    )
    return RegulatoryDNA(
        abi_sha256=dna.abi_sha256,
        programs=programs,
        maximum_implants=max(dna.maximum_implants, len(plan.skills), 1),
        maturity_evidence=dna.maturity_evidence,
        prune_evidence=dna.prune_evidence,
        maximum_churn_per_life=dna.maximum_churn_per_life,
    )


def _model_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _new_ppo(
    config: RLEcologyPilotConfig,
    *,
    initialization_seed: int,
    device: torch.device,
) -> MaskedRecurrentPPO:
    return MaskedRecurrentPPO(
        len(TELEMETRY_FEATURES),
        hidden_dimension=config.ppo_hidden_dimension,
        learning_rate=config.ppo_learning_rate,
        constraint_limits=ConstraintCosts(0.25, 0.75, 0.25),
        minimum_observation_support=config.ppo_minimum_rollout_decisions,
        initialization_seed=initialization_seed,
        device=device,
    )


def _build_life_network(
    spec: RLEnvironmentSpec,
    *,
    genome_seed: int,
    interface_seed: int,
    inherited: _LineageState | None,
    inherit: bool,
    device: torch.device,
) -> tuple[_FreshRLQNetwork, dict[str, object]]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(genome_seed)
        genome = LearnedGenome()
        interface = make_fresh_interface(spec.family, seed=interface_seed)
        online = _FreshRLQNetwork(genome=genome, interface=interface)
    interface.assert_disjoint_from(genome.parameters())
    pre_manifest = genome.heritable_manifest()
    if inherit:
        if inherited is None:
            raise RuntimeError("FULL inheritance requires a donor life")
        genome.load_heritable(inherited.genome_state, inherited.genome_manifest)
    post_manifest = genome.heritable_manifest()
    audit: dict[str, object] = {
        "genome_transport_applied": inherit,
        "donor_genome_sha256": (
            None if inherited is None else inherited.genome_manifest.state_sha256
        ),
        "recipient_preload_genome_sha256": pre_manifest.state_sha256,
        "recipient_initial_genome_sha256": post_manifest.state_sha256,
        "fresh_interface_sha256": interface.state_sha256,
        "fresh_interface": True,
        "fresh_phenotype_head": True,
        "fresh_body": True,
        "interface_disjoint_from_genome": True,
    }
    return online.to(device), audit


def _finish_pending_step(
    pending: _PendingStructuralDecision,
    *,
    next_observation: DetachedObservation,
    next_legal: Tensor,
    terminal: bool,
) -> tuple[FactualPPOStep, dict[str, object]]:
    duration = max(1, pending.duration)
    mean_environment_reward = pending.environment_reward_sum / duration
    mean_absolute_td_error = (
        0.0
        if pending.td_error_measurements == 0
        else pending.absolute_td_error_sum / pending.td_error_measurements
    )
    normalized_completed_episode_return = (
        0.0
        if pending.completed_episodes == 0
        else pending.completed_episode_return_sum
        / pending.completed_episodes
        / pending.maximum_episode_steps
    )
    structural_reward = normalized_completed_episode_return
    if not math.isfinite(structural_reward):
        raise FloatingPointError("structural PPO reward became non-finite")
    step = FactualPPOStep(
        observation=pending.observation,
        next_observation=next_observation,
        deployed_action=pending.deployed_action,
        behavior_log_probability=pending.behavior_log_probability,
        reward=structural_reward,
        duration=duration,
        terminal=terminal,
        legal_actions=pending.legal_actions,
        next_legal_actions=next_legal,
        constraint_costs=ConstraintCosts(
            pending.damage / duration,
            pending.compute / duration,
            pending.churn / duration,
        ),
    )
    audit: dict[str, object] = {
        "deployed_action": pending.deployed_action.value,
        "duration": duration,
        "reward_definition": (
            "MEAN_COMPLETED_EPISODE_RETURN_OVER_MAXIMUM_EPISODE_STEPS"
        ),
        "mean_environment_reward": mean_environment_reward,
        "completed_episode_return_sum": pending.completed_episode_return_sum,
        "completed_episodes": pending.completed_episodes,
        "maximum_episode_steps": pending.maximum_episode_steps,
        "normalized_completed_episode_return": normalized_completed_episode_return,
        "partial_episode_return_imputed": False,
        "terminated_episodes": pending.terminated_episodes,
        "truncated_episodes": pending.truncated_episodes,
        "mean_absolute_td_error": mean_absolute_td_error,
        "td_error_measurements": pending.td_error_measurements,
        "td_error_is_diagnostic_not_rewarded": True,
        "structural_reward": structural_reward,
        "terminal": terminal,
    }
    return step, audit


def _evaluate_frozen(
    network: _FreshRLQNetwork,
    plan: ImplantationPlan,
    spec: RLEnvironmentSpec,
    factory: EnvironmentFactory,
    *,
    seed: int,
    steps: int,
    device: torch.device,
) -> dict[str, object]:
    environment = factory()
    if not isinstance(environment, RLEnvironmentProtocol):
        raise TypeError("environment factory violates RLEnvironmentProtocol")
    stream = hashlib.sha256()
    reset_seeds: list[int] = []
    episode_returns: list[float] = []
    current_return = 0.0
    completed_episodes = 0
    history = _ObservationHistory(spec)
    network_was_training = network.training
    network.eval()
    try:
        raw, _ = environment.reset(seed=seed)
        reset_seeds.append(seed)
        representation = history.reset(_observation_tensor(raw, spec.observation_dimension))
        for interaction in range(steps):
            action = _select_dqn_action(
                network,
                representation,
                plan,
                action_count=spec.action_count,
                epsilon=0.0,
                generator=torch.Generator().manual_seed(seed + interaction),
                device=device,
            )
            raw_next, raw_reward, terminated, truncated, _ = environment.step(action)
            reward = float(raw_reward)
            if not math.isfinite(reward):
                raise ValueError("environment emitted a non-finite reward")
            next_tensor = _observation_tensor(raw_next, spec.observation_dimension)
            next_representation = history.append(next_tensor)
            record = {
                "observation": representation.values.tolist(),
                "valid": (
                    None if representation.valid is None else representation.valid.tolist()
                ),
                "action": action,
                "reward": reward,
                "next_observation": next_representation.values.tolist(),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "interaction": interaction,
            }
            stream.update(_canonical_bytes(record))
            current_return += reward
            if bool(terminated) or bool(truncated):
                episode_returns.append(current_return)
                current_return = 0.0
                completed_episodes += 1
                if interaction + 1 < steps:
                    reset_seed = _advance_internal_seed(seed, completed_episodes)
                    raw_reset, _ = environment.reset(seed=reset_seed)
                    reset_seeds.append(reset_seed)
                    representation = history.reset(
                        _observation_tensor(raw_reset, spec.observation_dimension)
                    )
            else:
                representation = next_representation
        if current_return or not episode_returns:
            episode_returns.append(current_return)
    finally:
        environment.close()
        network.train(network_was_training)
    return {
        "environment_steps": steps,
        "evaluation_calls": 1,
        "completed_episodes": completed_episodes,
        "mean_segment_return": sum(episode_returns) / len(episode_returns),
        "segment_returns": episode_returns,
        "stream_sha256": stream.hexdigest(),
        "reset_seeds": reset_seeds,
        "reset_seed_registry_sha256": _canonical_sha256(reset_seeds),
        "seed_namespace": EcologyExposure.INTERNAL_DEVELOPMENT.value,
    }


def _run_life(
    *,
    base_seed: int,
    life_index: int,
    spec: RLEnvironmentSpec,
    condition: RLEcologyCondition,
    inheritance_condition: RLInheritanceCondition,
    donor: _LineageState | None,
    environment_factory: EnvironmentFactory,
    config: RLEcologyPilotConfig,
    source_audit: Mapping[str, object],
) -> tuple[dict[str, object], _LineageState]:
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seeds = {
        "environment_training": _derive_internal_seed(base_seed, "environment_training", life_index),
        "environment_evaluation": _derive_internal_seed(
            base_seed, "environment_evaluation", life_index
        ),
        "genome_initialization": _derive_internal_seed(base_seed, "genome", life_index),
        "interface_initialization": _derive_internal_seed(base_seed, "interface", life_index),
        "epsilon_actions": _derive_internal_seed(base_seed, "epsilon", life_index),
        "replay_sampling": _derive_internal_seed(base_seed, "replay", life_index),
        "ppo_lineage": _derive_internal_seed(base_seed, "ppo_lineage", 0),
        "ppo_sampling": _derive_internal_seed(base_seed, "ppo_sampling", life_index),
        "ppo_update": _derive_internal_seed(base_seed, "ppo_update", life_index),
    }
    if any(value < RL_INTERNAL_DEVELOPMENT_SEED_OFFSET for value in seeds.values()):
        raise RuntimeError("an RL seed escaped the INTERNAL_DEVELOPMENT namespace")
    inherit = donor is not None and inheritance_condition is RLInheritanceCondition.FULL
    online, freshness = _build_life_network(
        spec,
        genome_seed=seeds["genome_initialization"],
        interface_seed=seeds["interface_initialization"],
        inherited=donor,
        inherit=inherit,
        device=device,
    )
    online_initial_sha256 = state_sha256(online.state_dict())
    target = copy.deepcopy(online).to(device)
    target.load_state_dict(online.state_dict(), strict=True)
    target.eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=config.learning_rate)
    replay = _ReplayBuffer(config.replay_capacity)
    regulatory_dna = (
        donor.regulatory_dna if inherit and donor is not None else RegulatoryDNA.reference()
    )
    ppo: MaskedRecurrentPPO | None = None
    ppo_preload_sha: str | None = None
    ppo_initial_sha: str | None = None
    ppo_transport_applied = False
    if condition is RLEcologyCondition.PPO_STRUCTURAL:
        ppo = _new_ppo(
            config,
            initialization_seed=seeds["ppo_lineage"],
            device=device,
        )
        ppo.assert_fresh_for_life()
        ppo_preload_sha = ppo.heritable_sha256()
        if inherit and donor is not None:
            if (
                donor.ppo_heritable_state is None
                or donor.ppo_heritable_sha256 is None
            ):
                raise RuntimeError("FULL PPO inheritance has no donor controller state")
            ppo.load_heritable_state_dict(donor.ppo_heritable_state)
            if ppo.heritable_sha256() != donor.ppo_heritable_sha256:
                raise RuntimeError("inherited PPO state changed during import")
            ppo_transport_applied = True
        if ppo.optimizer.state or ppo.recurrent_state is not None:
            raise RuntimeError("PPO lineage import leaked optimizer or recurrent runtime state")
        ppo_initial_sha = ppo.heritable_sha256()
        ppo.begin_life()
    initial_dna_sha = regulatory_dna.sha256()
    plan = _initial_plan(
        condition,
        regulatory_dna,
        spec,
        config.maximum_plan_skills,
    )
    life_initial_plan = plan
    previous_plan = plan
    compatible = _compatible_skills(spec)
    epsilon_generator = torch.Generator().manual_seed(seeds["epsilon_actions"])
    replay_generator = torch.Generator().manual_seed(seeds["replay_sampling"])
    ppo_generator = torch.Generator(device=device).manual_seed(seeds["ppo_sampling"])
    training_stream = hashlib.sha256()
    reset_seeds: list[int] = []
    plan_decisions: list[dict[str, object]] = []
    structural_reward_audits: list[dict[str, object]] = []
    factual_steps: list[FactualPPOStep] = []
    pending: _PendingStructuralDecision | None = None
    losses: list[float] = []
    td_errors: list[float] = []
    gradient_norms: list[float] = []
    rewards: list[float] = []
    episode_returns: list[float] = []
    current_episode_return = 0.0
    dqn_updates = 0
    target_syncs = 0
    last_loss = 0.0
    last_td_error = 0.0
    ema_reward = 0.0
    previous_ema_reward = 0.0
    maximum_replay_bytes = 0
    environment = environment_factory()
    if not isinstance(environment, RLEnvironmentProtocol):
        raise TypeError("environment factory violates RLEnvironmentProtocol")
    environment_type = type(environment).__name__
    history = _ObservationHistory(spec)
    try:
        raw_observation, _ = environment.reset(seed=seeds["environment_training"])
        reset_seeds.append(seeds["environment_training"])
        representation = history.reset(
            _observation_tensor(raw_observation, spec.observation_dimension)
        )
        completed_episodes = 0
        for step_index in range(config.environment_steps_per_life):
            completed_steps = step_index
            epsilon = _epsilon(config, completed_steps)
            if (
                condition is RLEcologyCondition.PPO_STRUCTURAL
                and step_index % config.structural_decision_interval == 0
            ):
                if ppo is None:
                    raise RuntimeError("PPO structural condition lacks its controller")
                observation = _telemetry_observation(
                    last_loss=last_loss,
                    last_td_error=last_td_error,
                    ema_reward=ema_reward,
                    reward_slope=ema_reward - previous_ema_reward,
                    epsilon=epsilon,
                    completed_steps=completed_steps,
                    config=config,
                    replay_size=len(replay),
                    plan=plan,
                    updates=dqn_updates,
                    device=device,
                )
                legal = _legal_options(
                    plan, previous_plan, compatible, config.maximum_plan_skills
                ).to(device)
                if pending is not None:
                    factual, reward_audit = _finish_pending_step(
                        pending,
                        next_observation=observation,
                        next_legal=legal,
                        terminal=False,
                    )
                    factual_steps.append(factual)
                    structural_reward_audits.append(reward_audit)
                decision = ppo.select(
                    observation,
                    legal,
                    evaluation=False,
                    generator=ppo_generator,
                )
                before = plan
                plan, previous_plan = _deploy_structural_option(
                    decision.option,
                    plan,
                    previous_plan,
                    compatible,
                    config.maximum_plan_skills,
                )
                changed = plan != before
                pending = _PendingStructuralDecision(
                    observation=observation,
                    legal_actions=legal,
                    deployed_action=decision.option,
                    behavior_log_probability=decision.behavior_log_probability,
                    maximum_episode_steps=spec.maximum_episode_steps,
                    churn=float(changed),
                )
                plan_decisions.append(
                    {
                        "interaction": step_index,
                        "option": decision.option.value,
                        "before_plan_sha256": before.sha256(),
                        "after_plan_sha256": plan.sha256(),
                        "changed": changed,
                        "fallback_to_noop": decision.fallback_to_noop,
                        "out_of_support": decision.out_of_support,
                        "telemetry_schema_sha256": observation.schema_sha256,
                        "telemetry": {
                            name: float(observation.vector[index].detach().cpu().item())
                            for index, name in enumerate(observation.feature_names)
                        },
                        "legal_options": [
                            option.value
                            for index, option in enumerate(DEFAULT_OPTIONS)
                            if bool(legal[index])
                        ],
                        "environment_action_control": False,
                    }
                )
            action = _select_dqn_action(
                online,
                representation,
                plan,
                action_count=spec.action_count,
                epsilon=epsilon,
                generator=epsilon_generator,
                device=device,
            )
            raw_next, raw_reward, terminated, truncated, _ = environment.step(action)
            reward = float(raw_reward)
            if not math.isfinite(reward):
                raise ValueError("environment emitted a non-finite reward")
            next_tensor = _observation_tensor(raw_next, spec.observation_dimension)
            next_representation = history.append(next_tensor)
            terminal = bool(terminated) or bool(truncated)
            replay.add(
                _ReplayTransition(
                    representation,
                    action,
                    reward,
                    next_representation,
                    terminal,
                )
            )
            maximum_replay_bytes = max(maximum_replay_bytes, replay.resident_bytes)
            training_stream.update(
                _canonical_bytes(
                    {
                        "observation": representation.values.tolist(),
                        "valid": (
                            None if representation.valid is None else representation.valid.tolist()
                        ),
                        "action": action,
                        "reward": reward,
                        "next_observation": next_representation.values.tolist(),
                        "terminal": terminal,
                        "interaction": step_index,
                    }
                )
            )
            previous_ema_reward = ema_reward
            ema_reward = 0.95 * ema_reward + 0.05 * reward
            rewards.append(reward)
            current_episode_return += reward
            if pending is not None:
                pending.duration += 1
                pending.environment_reward_sum += reward
                pending.terminated_episodes += int(bool(terminated))
                pending.truncated_episodes += int(bool(truncated))
                if terminal:
                    pending.completed_episode_return_sum += current_episode_return
                    pending.completed_episodes += 1
                pending.damage += max(0.0, -reward)
                pending.compute += len(plan.skills) / max(1, len(compatible))
            completed = step_index + 1
            if completed >= config.learning_starts and completed % config.dqn_update_interval == 0:
                for _ in range(config.gradient_updates_per_interval):
                    last_loss, last_td_error, gradient_norm = _dqn_update(
                        online,
                        target,
                        optimizer,
                        replay,
                        plan,
                        config=config,
                        replay_generator=replay_generator,
                        device=device,
                    )
                    dqn_updates += 1
                    losses.append(last_loss)
                    td_errors.append(last_td_error)
                    gradient_norms.append(gradient_norm)
                    if pending is not None:
                        pending.absolute_td_error_sum += abs(last_td_error)
                        pending.td_error_measurements += 1
            if completed % config.target_sync_interval == 0:
                target.load_state_dict(online.state_dict(), strict=True)
                target_syncs += 1
            if terminal:
                episode_returns.append(current_episode_return)
                current_episode_return = 0.0
                completed_episodes += 1
                if completed < config.environment_steps_per_life:
                    reset_seed = _advance_internal_seed(
                        seeds["environment_training"], completed_episodes
                    )
                    raw_reset, _ = environment.reset(seed=reset_seed)
                    reset_seeds.append(reset_seed)
                    representation = history.reset(
                        _observation_tensor(raw_reset, spec.observation_dimension)
                    )
            else:
                representation = next_representation
        if current_episode_return or not episode_returns:
            episode_returns.append(current_episode_return)
    finally:
        environment.close()
    if dqn_updates != config.expected_dqn_updates_per_life:
        raise RuntimeError("DQN update work diverged from the matched schedule")
    online_final_sha256 = state_sha256(online.state_dict())
    learner_changed = online_final_sha256 != online_initial_sha256
    if dqn_updates > 0 and not learner_changed:
        raise RuntimeError("DQN reported optimizer updates without changing its learner")

    ppo_status = "NOT_APPLICABLE_STATIC_CONDITION"
    ppo_update: dict[str, object] | None = None
    if ppo is not None:
        final_observation = _telemetry_observation(
            last_loss=last_loss,
            last_td_error=last_td_error,
            ema_reward=ema_reward,
            reward_slope=ema_reward - previous_ema_reward,
            epsilon=_epsilon(config, config.environment_steps_per_life),
            completed_steps=config.environment_steps_per_life,
            config=config,
            replay_size=len(replay),
            plan=plan,
            updates=dqn_updates,
            device=device,
        )
        final_legal = _legal_options(
            plan, previous_plan, compatible, config.maximum_plan_skills
        ).to(device)
        if pending is None:
            raise RuntimeError("PPO condition produced no factual structural decision")
        factual, reward_audit = _finish_pending_step(
            pending,
            next_observation=final_observation,
            next_legal=final_legal,
            terminal=True,
        )
        factual_steps.append(factual)
        structural_reward_audits.append(reward_audit)
        ppo.end_life()
        if len(factual_steps) < config.ppo_minimum_rollout_decisions:
            ppo_status = "UNDER_SUPPORTED_NO_UPDATE"
        else:
            stats = ppo.update(
                (FactualRollout(tuple(factual_steps)),),
                epochs=config.ppo_epochs,
                minibatch_lives=config.ppo_minibatch_lives,
                seed=seeds["ppo_update"],
            )
            ppo_status = "UPDATED_FROM_FACTUAL_OUTER_ROLLOUT"
            ppo_update = {
                "transitions": stats.transitions,
                "lives": stats.lives,
                "epochs": stats.epochs,
                "total_loss": stats.total_loss,
                "gradient_norm": stats.gradient_norm,
                "update_sha256": stats.update_sha256,
            }
        regulatory_dna = _commit_plan_to_dna(regulatory_dna, spec.layout, plan)

    frozen_state = {
        "online": online.state_dict(),
        "plan": plan.to_dict(),
        "regulatory_dna": regulatory_dna.to_dict(),
        "ppo": None if ppo is None else ppo.state_dict(),
    }
    frozen_before = state_sha256(frozen_state)
    evaluation = _evaluate_frozen(
        online,
        plan,
        spec,
        environment_factory,
        seed=seeds["environment_evaluation"],
        steps=config.evaluation_steps_per_life,
        device=device,
    )
    frozen_after = state_sha256(
        {
            "online": online.state_dict(),
            "plan": plan.to_dict(),
            "regulatory_dna": regulatory_dna.to_dict(),
            "ppo": None if ppo is None else ppo.state_dict(),
        }
    )
    if frozen_before != frozen_after:
        raise RuntimeError("frozen RL evaluation mutated learner or structural state")

    genome_state, genome_manifest = online.genome.export_heritable()
    if ppo is not None and ppo.recurrent_state is not None:
        raise RuntimeError("PPO recurrent runtime state leaked across a life boundary")
    ppo_state = None if ppo is None else ppo.heritable_state_dict()
    ppo_sha = None if ppo is None else ppo.heritable_sha256()
    lineage = _LineageState(
        genome_state=genome_state,
        genome_manifest=genome_manifest,
        regulatory_dna=regulatory_dna,
        ppo_heritable_state=ppo_state,
        ppo_heritable_sha256=ppo_sha,
    )
    online_parameters = _model_parameter_count(online)
    target_parameters = _model_parameter_count(target)
    ppo_parameters = 0 if ppo is None else sum(item.numel() for item in ppo.parameters())
    inheritance_audit = {
        **freshness,
        "requested": inheritance_condition.value,
        "donor_available": donor is not None,
        "regulatory_dna_transport_applied": inherit,
        "donor_regulatory_dna_sha256": (
            None if donor is None else donor.regulatory_dna.sha256()
        ),
        "recipient_initial_regulatory_dna_sha256": initial_dna_sha,
        "recipient_final_regulatory_dna_sha256": regulatory_dna.sha256(),
        "ppo_applicable": ppo is not None,
        "ppo_transport_applied": ppo_transport_applied,
        "donor_ppo_sha256": (
            None if donor is None else donor.ppo_heritable_sha256
        ),
        "recipient_preload_ppo_sha256": ppo_preload_sha,
        "recipient_initial_ppo_sha256": ppo_initial_sha,
        "ppo_lineage_state_scope": (
            "HERITABLE_POLICY_SUPPORT_OOD_DUALS_HPARAMS_NO_OPTIMIZER_NO_HIDDEN"
        ),
        "dqn_optimizer_slots_inherited": False,
        "ppo_optimizer_slots_inherited": False,
        "ppo_recurrent_hidden_inherited": False,
        "ppo_optimizer_fresh_before_training": True,
        "ppo_recurrent_hidden_fresh_before_training": True,
        "replay_inherited": False,
        "target_network_inherited": False,
        "fresh_dqn_optimizer": True,
        "fresh_replay_empty_at_life_start": True,
        "fresh_target_created_at_life_start": True,
    }
    payload: dict[str, object] = {
        "life_index": life_index,
        "family": spec.family.value,
        "environment_id": spec.environment_id,
        "layout": spec.layout.name,
        "exposure": EcologyExposure.INTERNAL_DEVELOPMENT.value,
        "condition": condition.value,
        "inheritance": inheritance_audit,
        "seeds": seeds,
        "seed_registry_sha256": _canonical_sha256(seeds),
        "source": dict(source_audit),
        "environment_type": environment_type,
        "environment_action_controller": "DQN_EPSILON_GREEDY",
        "structural_controller_environment_action_access": False,
        "training": {
            "environment_steps": config.environment_steps_per_life,
            "dqn_updates": dqn_updates,
            "target_syncs": target_syncs,
            "mean_reward": sum(rewards) / len(rewards),
            "episode_segment_returns": episode_returns,
            "mean_dqn_loss": 0.0 if not losses else sum(losses) / len(losses),
            "mean_absolute_td_error": (
                0.0 if not td_errors else sum(td_errors) / len(td_errors)
            ),
            "maximum_gradient_norm_observed": (
                0.0 if not gradient_norms else max(gradient_norms)
            ),
            "stream_sha256": training_stream.hexdigest(),
            "reset_seeds": reset_seeds,
            "reset_seed_registry_sha256": _canonical_sha256(reset_seeds),
            "online_model_sha256_before_training": online_initial_sha256,
            "online_model_sha256_after_training": online_final_sha256,
            "learner_changed": learner_changed,
        },
        "evaluation": {
            **evaluation,
            "frozen_state_sha256_before": frozen_before,
            "frozen_state_sha256_after": frozen_after,
            "hash_invariant": True,
            "epsilon": 0.0,
            "gradient_updates": 0,
        },
        "structural": {
            "initial_plan": life_initial_plan.to_dict(),
            "final_plan": plan.to_dict(),
            "plan_decisions": plan_decisions,
            "factual_reward_audit": structural_reward_audits,
            "factual_reward_definition": (
                "MEAN_COMPLETED_EPISODE_RETURN_OVER_MAXIMUM_EPISODE_STEPS"
            ),
            "credit_assignment": "FACTUAL_DELAYED_DURATION_AWARE_GAE",
            "decision_opportunities": config.expected_structural_decisions_per_life,
            "factual_rollout_steps": len(factual_steps),
            "ppo_status": ppo_status,
            "ppo_update": ppo_update,
            "ppo_sha256": ppo_sha,
            "ppo_sha256_scope": "HERITABLE_STATE_EXCLUDES_OPTIMIZER_AND_HIDDEN",
            "terminal_plan_committed_to_regulatory_dna": ppo is not None,
            "telemetry_features": list(TELEMETRY_FEATURES),
            "telemetry_detached": True,
            "controller_calendar_access": False,
            "constant_zero_calendar_features": [
                "epsilon",
                "interaction_fraction",
                "replay_fraction",
                "update_fraction",
            ],
            "semantics_free_aliases_masked": [
                OptionKind.REUSE.value,
                OptionKind.MATURE.value,
                OptionKind.PROTECT.value,
            ],
        },
        "resources": {
            "online_parameters": online_parameters,
            "target_parameters": target_parameters,
            "outer_ppo_parameters": ppo_parameters,
            "resident_parameters": online_parameters + target_parameters + ppo_parameters,
            "maximum_replay_bytes": maximum_replay_bytes,
            "training_environment_interactions": config.environment_steps_per_life,
            "evaluation_environment_interactions": config.evaluation_steps_per_life,
            "total_environment_interactions": (
                config.environment_steps_per_life + config.evaluation_steps_per_life
            ),
            "dqn_optimizer_updates": dqn_updates,
            "outer_ppo_optimizer_updates": 1 if ppo_update is not None else 0,
            "evaluation_calls": 1,
        },
        "genome_final_sha256": genome_manifest.state_sha256,
        "regulatory_dna_final_sha256": regulatory_dna.sha256(),
        "sealed_evaluation_access": False,
        "validation_or_test_seed_used": False,
    }
    return payload, lineage


def _resolve_factories(
    environment_factories: Mapping[EcologyFamily, EnvironmentFactory] | None,
) -> dict[EcologyFamily, EnvironmentFactory]:
    selected = (
        default_gymnasium_environment_factories()
        if environment_factories is None
        else dict(environment_factories)
    )
    expected = {EcologyFamily.CARTPOLE, EcologyFamily.ACROBOT}
    if set(selected) != expected:
        raise ValueError("RL ecology requires exactly CartPole and Acrobot factories")
    if not all(callable(item) for item in selected.values()):
        raise TypeError("RL environment factories must be callable")
    return selected


def _enable_fail_closed_determinism() -> dict[str, object]:
    """Enable deterministic donor construction across independent processes."""

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("PyTorch deterministic algorithms did not remain enabled")
    if torch.backends.cudnn.benchmark:
        raise RuntimeError("cuDNN benchmark must remain disabled")
    return {
        "fail_closed": True,
        "torch_deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }


def run_rl_ecology_pilot(
    *,
    seed: int,
    condition: RLEcologyCondition,
    inheritance_condition: RLInheritanceCondition,
    environment_factories: Mapping[EcologyFamily, EnvironmentFactory] | None = None,
    config: RLEcologyPilotConfig | None = None,
    rl_config_root: Path | None = None,
) -> RLEcologyPilotArtifact:
    """Run two real online-DQN lives in a counterbalanced RL family order."""

    determinism_audit = _enable_fail_closed_determinism()
    if not isinstance(condition, RLEcologyCondition):
        raise TypeError("condition must be an RLEcologyCondition")
    if not isinstance(inheritance_condition, RLInheritanceCondition):
        raise TypeError("inheritance_condition must be an RLInheritanceCondition")
    resolved = RLEcologyPilotConfig() if config is None else config
    factories = _resolve_factories(environment_factories)
    specs = {spec.family: spec for spec in reference_rl_specs()}
    if condition is RLEcologyCondition.ALL_COMPATIBLE and any(
        len(_compatible_skills(spec)) > resolved.maximum_plan_skills
        for spec in specs.values()
    ):
        raise ValueError(
            "ALL_COMPATIBLE requires maximum_plan_skills to cover every compatible primitive"
        )
    repository_root = Path(__file__).resolve().parents[3]
    source_root = (
        repository_root / "phase3_5/configs/multidomain"
        if rl_config_root is None
        else rl_config_root.resolve()
    )
    source_audits: dict[EcologyFamily, dict[str, object]] = {}
    for family, spec in specs.items():
        audit = audit_rl_spec(source_root, spec)
        source_audits[family] = {
            "environment_spec_sha256": spec.sha256(),
            "source_config_file": spec.source_config_file,
            "source_config_sha256": audit.source_sha256,
            "source_parsed": False,
        }
    order = counterbalanced_rl_order(seed)
    lives: list[dict[str, object]] = []
    donor: _LineageState | None = None
    for life_index, family in enumerate(order):
        life, donor = _run_life(
            base_seed=seed,
            life_index=life_index,
            spec=specs[family],
            condition=condition,
            inheritance_condition=inheritance_condition,
            donor=donor,
            environment_factory=factories[family],
            config=resolved,
            source_audit=source_audits[family],
        )
        lives.append(life)
    work_signatures = [
        {
            "environment_steps": cast(dict[str, object], life["training"])[
                "environment_steps"
            ],
            "dqn_updates": cast(dict[str, object], life["training"])["dqn_updates"],
            "evaluation_steps": cast(dict[str, object], life["evaluation"])[
                "environment_steps"
            ],
            "evaluation_calls": cast(dict[str, object], life["evaluation"])[
                "evaluation_calls"
            ],
        }
        for life in lives
    ]
    payload: dict[str, object] = {
        "schema": RL_ECOLOGY_RUN_SCHEMA,
        "status": RL_ECOLOGY_ARTIFACT_STATUS,
        "confirmatory": False,
        "seed": seed,
        "condition": condition.value,
        "inheritance_condition": inheritance_condition.value,
        "counterbalance": {
            "method": "TWO_PERIOD_WILLIAMS_BY_SEED_PARITY",
            "order": [family.value for family in order],
        },
        "config": resolved.to_dict(),
        "config_sha256": _canonical_sha256(resolved.to_dict()),
        "implementation_source_sha256": _sha256_file(Path(__file__)),
        "matched_work_contract": {
            "unit": "LIFE",
            "signatures": work_signatures,
            "same_environment_steps": len(
                {item["environment_steps"] for item in work_signatures}
            )
            == 1,
            "same_dqn_updates": len({item["dqn_updates"] for item in work_signatures}) == 1,
            "same_evaluation_steps": len(
                {item["evaluation_steps"] for item in work_signatures}
            )
            == 1,
            "same_evaluation_calls": len(
                {item["evaluation_calls"] for item in work_signatures}
            )
            == 1,
            "outer_ppo_updates_reported_separately": True,
            "determinism": determinism_audit,
        },
        "lives": lives,
        "totals": {
            "training_environment_interactions": (
                2 * resolved.environment_steps_per_life
            ),
            "evaluation_environment_interactions": (
                2 * resolved.evaluation_steps_per_life
            ),
            "dqn_optimizer_updates": 2 * resolved.expected_dqn_updates_per_life,
            "evaluation_calls": 2,
        },
        "environment_action_controller": "DQN_EPSILON_GREEDY",
        "outer_ppo_scope": "SLOW_PRIMITIVE_PLAN_ONLY",
        "online_environment_interactions": True,
        "action_imitation_objective": False,
        "replay_fresh_per_life": True,
        "target_network_fresh_per_life": True,
        "optimizer_fresh_per_life": True,
        "ppo_optimizer_slots_in_lineage": False,
        "ppo_recurrent_hidden_in_lineage": False,
        "seed_namespace": EcologyExposure.INTERNAL_DEVELOPMENT.value,
        "validation_access": False,
        "sealed_test_access": False,
    }
    return RLEcologyPilotArtifact.create(payload)


def run_paired_rl_ecology_pilot(
    *,
    seed: int,
    condition: RLEcologyCondition,
    environment_factories: Mapping[EcologyFamily, EnvironmentFactory] | None = None,
    config: RLEcologyPilotConfig | None = None,
    rl_config_root: Path | None = None,
) -> RLEcologyPilotArtifact:
    """Run the paired FULL/RESET inheritance branches with identical work budgets."""

    factories = _resolve_factories(environment_factories)
    full = run_rl_ecology_pilot(
        seed=seed,
        condition=condition,
        inheritance_condition=RLInheritanceCondition.FULL,
        environment_factories=factories,
        config=config,
        rl_config_root=rl_config_root,
    )
    reset = run_rl_ecology_pilot(
        seed=seed,
        condition=condition,
        inheritance_condition=RLInheritanceCondition.RESET,
        environment_factories=factories,
        config=config,
        rl_config_root=rl_config_root,
    )
    full_lives = cast(list[dict[str, object]], full.payload["lives"])
    reset_lives = cast(list[dict[str, object]], reset.payload["lives"])
    full_first_training = cast(dict[str, object], full_lives[0]["training"])
    reset_first_training = cast(dict[str, object], reset_lives[0]["training"])
    if full_first_training["stream_sha256"] != reset_first_training["stream_sha256"]:
        raise RuntimeError("paired inheritance branches diverged before inheritance")
    full_work = full.payload["matched_work_contract"]
    reset_work = reset.payload["matched_work_contract"]
    if full_work != reset_work:
        raise RuntimeError("FULL and RESET branches used different work budgets")
    payload = {
        "schema": RL_ECOLOGY_PAIR_SCHEMA,
        "status": RL_ECOLOGY_ARTIFACT_STATUS,
        "confirmatory": False,
        "seed": seed,
        "condition": condition.value,
        "branches": {"FULL": full.to_dict(), "RESET": reset.to_dict()},
        "paired_audit": {
            "same_first_life_training_stream": True,
            "same_family_order": full.payload["counterbalance"] == reset.payload["counterbalance"],
            "same_work_contract": True,
            "branch_unit": "SEED",
            "second_life_intervention": "FULL_VS_RESET_GENOME_REGULATORY_DNA_AND_PPO_IF_APPLICABLE",
        },
        "seed_namespace": EcologyExposure.INTERNAL_DEVELOPMENT.value,
        "validation_access": False,
        "sealed_test_access": False,
    }
    return RLEcologyPilotArtifact.create(payload)


def write_rl_ecology_artifact(path: Path, artifact: RLEcologyPilotArtifact) -> None:
    """Atomically publish JSON while refusing to overwrite an existing artifact."""

    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite RL ecology artifact: {target}")
    encoded = json.dumps(
        artifact.to_dict(),
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode()
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, target)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


__all__ = [
    "RL_ECOLOGY_ARTIFACT_STATUS",
    "RL_ECOLOGY_PAIR_SCHEMA",
    "RL_ECOLOGY_RUN_SCHEMA",
    "EnvironmentFactory",
    "RLEcologyCondition",
    "RLEcologyPilotArtifact",
    "RLEcologyPilotConfig",
    "RLInheritanceCondition",
    "counterbalanced_rl_order",
    "default_gymnasium_environment_factories",
    "run_paired_rl_ecology_pilot",
    "run_rl_ecology_pilot",
    "write_rl_ecology_artifact",
]
