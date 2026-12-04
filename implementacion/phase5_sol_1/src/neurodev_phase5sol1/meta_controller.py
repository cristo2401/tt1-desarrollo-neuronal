"""Masked recurrent PPO for auditable control across organism lives.

The controller consumes only :class:`DetachedObservation` values.  A rollout is
one complete life and contains factual deployments rather than proposals or
counterfactual transitions.  Reward and the three safety costs remain distinct:
PPO optimizes reward while an explicit Lagrangian penalizes damage, compute and
structural churn.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, cast

import torch
from torch import Tensor, nn

from .controller import DEFAULT_OPTIONS, DetachedObservation, OptionKind
from .transactions import deep_clone_state, state_sha256

PPO_STATE_SCHEMA: Final = "phase5-sol1-masked-recurrent-ppo-v1"
PPO_HERITABLE_SCHEMA: Final = "phase5-sol1-masked-recurrent-ppo-heritable-v1"
LAGRANGIAN_STATE_SCHEMA: Final = "phase5-sol1-constraint-lagrangian-v1"
NOOP_INDEX: Final = DEFAULT_OPTIONS.index(OptionKind.NOOP)


class ConstraintKind(StrEnum):
    DAMAGE = "damage"
    COMPUTE = "compute"
    CHURN = "churn"


CONSTRAINT_KINDS: Final[tuple[ConstraintKind, ...]] = tuple(ConstraintKind)


@dataclass(frozen=True, slots=True)
class ConstraintCosts:
    damage: float
    compute: float
    churn: float

    def __post_init__(self) -> None:
        values = (self.damage, self.compute, self.churn)
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("constraint costs must be finite and non-negative")

    def as_tensor(self, *, device: torch.device | str = "cpu") -> Tensor:
        return torch.tensor(
            (self.damage, self.compute, self.churn),
            dtype=torch.float32,
            device=device,
        )

    @classmethod
    def from_tensor(cls, values: Tensor) -> ConstraintCosts:
        if values.shape != (len(CONSTRAINT_KINDS),):
            raise ValueError("constraint cost tensor has an invalid shape")
        detached = values.detach().cpu()
        return cls(*(float(value.item()) for value in detached))

    def to_dict(self) -> dict[str, float]:
        return {
            ConstraintKind.DAMAGE.value: self.damage,
            ConstraintKind.COMPUTE.value: self.compute,
            ConstraintKind.CHURN.value: self.churn,
        }


@dataclass(frozen=True, slots=True)
class FactualPPOStep:
    """One transition for the option that was actually deployed."""

    observation: DetachedObservation
    next_observation: DetachedObservation
    deployed_action: OptionKind
    behavior_log_probability: float
    reward: float
    duration: int
    terminal: bool
    legal_actions: Tensor
    next_legal_actions: Tensor
    constraint_costs: ConstraintCosts

    def __post_init__(self) -> None:
        if self.observation.schema_sha256 != self.next_observation.schema_sha256:
            raise ValueError("factual observations must use one safe schema")
        if self.observation.vector.shape != self.next_observation.vector.shape:
            raise ValueError("factual observation shapes must match")
        legal = _validate_legal_mask(self.legal_actions, "legal_actions")
        next_legal = _validate_legal_mask(self.next_legal_actions, "next_legal_actions")
        action_index = DEFAULT_OPTIONS.index(self.deployed_action)
        if not bool(legal[action_index]):
            raise ValueError("the factually deployed action must have been legal")
        if not math.isfinite(self.behavior_log_probability) or self.behavior_log_probability > 1e-6:
            raise ValueError("behavior log-probability must be finite and at most zero")
        if not math.isfinite(self.reward):
            raise ValueError("factual reward must be finite")
        if not isinstance(self.duration, int) or isinstance(self.duration, bool):
            raise TypeError("option duration must be an integer")
        if self.duration < 1:
            raise ValueError("option duration must be positive")
        if not isinstance(self.terminal, bool):
            raise TypeError("terminal must be boolean")
        object.__setattr__(self, "legal_actions", legal)
        object.__setattr__(self, "next_legal_actions", next_legal)


@dataclass(frozen=True, slots=True)
class FactualRollout:
    """A complete factual life; recurrent state is zero at its first step."""

    steps: tuple[FactualPPOStep, ...]

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("a factual life rollout cannot be empty")
        schema = self.steps[0].observation.schema_sha256
        dimension = self.steps[0].observation.vector.numel()
        for index, step in enumerate(self.steps):
            if (
                step.observation.schema_sha256 != schema
                or step.observation.vector.numel() != dimension
            ):
                raise ValueError("every step in a life must share one observation schema")
            if step.terminal != (index == len(self.steps) - 1):
                raise ValueError("a factual rollout must terminate exactly at the life boundary")
            if index + 1 < len(self.steps):
                successor = self.steps[index + 1]
                if not torch.equal(step.next_observation.vector, successor.observation.vector):
                    raise ValueError("factual transitions must form a contiguous life")
                if not torch.equal(step.next_legal_actions, successor.legal_actions):
                    raise ValueError("successive factual legal masks must agree")

    @property
    def schema_sha256(self) -> str:
        return self.steps[0].observation.schema_sha256

    @property
    def observation_dimension(self) -> int:
        return self.steps[0].observation.vector.numel()


@dataclass(frozen=True, slots=True)
class GAEResult:
    reward_advantages: Tensor
    reward_returns: Tensor
    constraint_advantages: Tensor


def duration_aware_gae(
    *,
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    durations: Tensor,
    terminals: Tensor,
    constraint_costs: Tensor,
    constraint_limits: Tensor,
    discount: float,
    gae_lambda: float,
) -> GAEResult:
    """Compute reward and constraint GAE without folding costs into reward."""

    length = rewards.numel()
    if rewards.ndim != 1 or length < 1:
        raise ValueError("GAE rewards must be a non-empty vector")
    if values.shape != (length,) or next_values.shape != (length,):
        raise ValueError("GAE value vectors have an invalid shape")
    if durations.shape != (length,) or terminals.shape != (length,):
        raise ValueError("GAE duration/terminal vectors have an invalid shape")
    if constraint_costs.shape != (length, len(CONSTRAINT_KINDS)):
        raise ValueError("GAE constraint costs have an invalid shape")
    if constraint_limits.shape != (len(CONSTRAINT_KINDS),):
        raise ValueError("GAE constraint limits have an invalid shape")
    tensors = (rewards, values, next_values, durations, constraint_costs, constraint_limits)
    if any(not tensor.is_floating_point() for tensor in tensors):
        raise TypeError("GAE numeric inputs must be floating tensors")
    if terminals.dtype is not torch.bool:
        raise TypeError("GAE terminals must use torch.bool")
    if any(not bool(torch.isfinite(tensor).all()) for tensor in tensors):
        raise ValueError("GAE inputs must be finite")
    if bool((durations < 1.0).any()):
        raise ValueError("GAE durations must be positive")
    if bool((constraint_costs < 0.0).any()) or bool((constraint_limits < 0.0).any()):
        raise ValueError("GAE constraint values must be non-negative")
    if not 0.0 < discount <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("GAE discount/lambda are outside their domains")

    reward_advantages = torch.zeros_like(rewards)
    constraint_advantages = torch.zeros_like(constraint_costs)
    reward_carry = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    constraint_carry = torch.zeros(
        len(CONSTRAINT_KINDS), dtype=constraint_costs.dtype, device=constraint_costs.device
    )
    for index in range(length - 1, -1, -1):
        continuation = (~terminals[index]).to(rewards.dtype)
        step_discount = discount ** durations[index]
        trace_discount = step_discount * (gae_lambda ** durations[index])
        reward_delta = (
            rewards[index] + step_discount * continuation * next_values[index] - values[index]
        )
        reward_carry = reward_delta + trace_discount * continuation * reward_carry
        reward_advantages[index] = reward_carry

        excess_cost = constraint_costs[index] - constraint_limits * durations[index]
        constraint_carry = excess_cost + trace_discount * continuation * constraint_carry
        constraint_advantages[index] = constraint_carry
    return GAEResult(
        reward_advantages=reward_advantages,
        reward_returns=reward_advantages + values,
        constraint_advantages=constraint_advantages,
    )


class ConstraintLagrangian:
    """Projected dual ascent over cost rates, independent of reward storage."""

    def __init__(
        self,
        limits: ConstraintCosts,
        *,
        learning_rate: float = 0.05,
        maximum_multiplier: float = 100.0,
        device: torch.device | str = "cpu",
    ) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("Lagrangian learning rate must be finite and positive")
        if not math.isfinite(maximum_multiplier) or maximum_multiplier <= 0.0:
            raise ValueError("maximum multiplier must be finite and positive")
        self.learning_rate = learning_rate
        self.maximum_multiplier = maximum_multiplier
        self.device = torch.device(device)
        self.limits = limits.as_tensor(device=self.device)
        self.multipliers = torch.zeros_like(self.limits)
        self.update_count = 0

    def to(self, device: torch.device | str) -> ConstraintLagrangian:
        """Move every live dual tensor while preserving the portable state schema."""

        requested = torch.device(device)
        self.limits = self.limits.to(device=requested, dtype=torch.float32)
        resolved = self.limits.device
        self.multipliers = self.multipliers.to(device=resolved, dtype=torch.float32)
        self.device = resolved
        return self

    def update(self, observed_rates: Tensor) -> Tensor:
        rates = observed_rates.to(device=self.device, dtype=torch.float32)
        if rates.shape != self.limits.shape or not bool(torch.isfinite(rates).all()):
            raise ValueError("constraint rates are invalid")
        if bool((rates < 0.0).any()):
            raise ValueError("constraint rates must be non-negative")
        self.multipliers.add_(self.learning_rate * (rates - self.limits))
        self.multipliers.clamp_(0.0, self.maximum_multiplier)
        self.update_count += 1
        return self.multipliers.detach().clone()

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": LAGRANGIAN_STATE_SCHEMA,
            "learning_rate": self.learning_rate,
            "maximum_multiplier": self.maximum_multiplier,
            "limits": self.limits.detach().cpu().clone(),
            "multipliers": self.multipliers.detach().cpu().clone(),
            "update_count": self.update_count,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {
            "schema",
            "learning_rate",
            "maximum_multiplier",
            "limits",
            "multipliers",
            "update_count",
        }
        if set(state) != expected or state["schema"] != LAGRANGIAN_STATE_SCHEMA:
            raise ValueError("unsupported constraint Lagrangian state")
        if float(cast(float, state["learning_rate"])) != self.learning_rate:
            raise ValueError("Lagrangian learning-rate mismatch")
        if float(cast(float, state["maximum_multiplier"])) != self.maximum_multiplier:
            raise ValueError("Lagrangian multiplier bound mismatch")
        limits = _tensor(state["limits"], "Lagrangian limits")
        multipliers = _tensor(state["multipliers"], "Lagrangian multipliers")
        if limits.shape != self.limits.shape or multipliers.shape != self.multipliers.shape:
            raise ValueError("Lagrangian tensor shape mismatch")
        if not bool(torch.isfinite(limits).all()) or not bool(torch.isfinite(multipliers).all()):
            raise ValueError("Lagrangian tensors must be finite")
        if not torch.equal(limits.to(self.limits), self.limits):
            raise ValueError("Lagrangian constraint limits mismatch")
        if bool((multipliers < 0.0).any()) or bool((multipliers > self.maximum_multiplier).any()):
            raise ValueError("Lagrangian multipliers are outside their domain")
        update_count = _integer(state["update_count"], "Lagrangian update count")
        if update_count < 0:
            raise ValueError("Lagrangian update count cannot be negative")
        self.multipliers.copy_(multipliers.to(self.multipliers))
        self.update_count = update_count


class _RecurrentActorCritic(nn.Module):
    def __init__(self, observation_dimension: int, hidden_dimension: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_dimension, hidden_dimension),
            nn.LayerNorm(hidden_dimension),
            nn.Tanh(),
        )
        self.recurrent = nn.GRUCell(hidden_dimension, hidden_dimension)
        self.actor = nn.Linear(hidden_dimension, len(DEFAULT_OPTIONS))
        self.critic = nn.Linear(hidden_dimension, 1)

    def step(self, observation: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded = cast(Tensor, self.encoder(observation))
        next_hidden = self.recurrent(encoded, hidden)
        logits = self.actor(next_hidden)
        value = self.critic(next_hidden).squeeze(-1)
        return logits, value, next_hidden

    def unroll(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        if observations.ndim != 2:
            raise ValueError("recurrent observations must be rank two")
        hidden = torch.zeros(
            (1, self.recurrent.hidden_size),
            dtype=observations.dtype,
            device=observations.device,
        )
        logits: list[Tensor] = []
        values: list[Tensor] = []
        for observation in observations:
            step_logits, step_value, hidden = self.step(observation.unsqueeze(0), hidden)
            logits.append(step_logits.squeeze(0))
            values.append(step_value.squeeze(0))
        return torch.stack(logits), torch.stack(values)


@dataclass(frozen=True, slots=True)
class PPODecision:
    option: OptionKind
    behavior_log_probability: float
    value: float
    fallback_to_noop: bool
    out_of_support: bool
    policy_probabilities: dict[str, float]


@dataclass(frozen=True, slots=True)
class PPOUpdateStats:
    total_loss: float
    reward_policy_loss: float
    constraint_policy_loss: float
    value_loss: float
    entropy: float
    gradient_norm: float
    approximate_kl: float
    clip_fraction: float
    transitions: int
    lives: int
    epochs: int
    constraint_rates: dict[str, float]
    constraint_violations: dict[str, float]
    multipliers_before: dict[str, float]
    multipliers_after: dict[str, float]
    update_sha256: str


@dataclass(frozen=True, slots=True)
class _PreparedLife:
    observations: Tensor
    actions: Tensor
    old_log_probabilities: Tensor
    legal_actions: Tensor
    reward_advantages: Tensor
    reward_returns: Tensor
    constraint_advantages: Tensor


class MaskedRecurrentPPO:
    """Small GRU actor--critic with legal masking and constrained PPO updates."""

    def __init__(
        self,
        observation_dimension: int,
        *,
        hidden_dimension: int = 32,
        learning_rate: float = 3e-4,
        discount: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coefficient: float = 0.01,
        value_coefficient: float = 0.5,
        maximum_gradient_norm: float = 0.5,
        constraint_limits: ConstraintCosts | None = None,
        lagrangian_learning_rate: float = 0.05,
        maximum_lagrange_multiplier: float = 100.0,
        minimum_observation_support: int = 8,
        ood_tolerance: float = 0.1,
        initialization_seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        if observation_dimension < 1 or hidden_dimension < 1:
            raise ValueError("PPO architecture dimensions must be positive")
        positive = {
            "learning_rate": learning_rate,
            "maximum_gradient_norm": maximum_gradient_norm,
        }
        if any(not math.isfinite(value) or value <= 0.0 for value in positive.values()):
            raise ValueError("PPO positive scales are invalid")
        if not 0.0 < discount <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("PPO discount/lambda are outside their domains")
        if not 0.0 < clip_ratio < 1.0:
            raise ValueError("PPO clip ratio must lie in (0, 1)")
        if entropy_coefficient < 0.0 or value_coefficient < 0.0:
            raise ValueError("PPO loss coefficients cannot be negative")
        if minimum_observation_support < 1:
            raise ValueError("minimum observation support must be positive")
        if ood_tolerance < 0.0 or not math.isfinite(ood_tolerance):
            raise ValueError("OOD tolerance must be finite and non-negative")
        if initialization_seed < 0:
            raise ValueError("initialization seed cannot be negative")
        self.observation_dimension = observation_dimension
        self.hidden_dimension = hidden_dimension
        self.learning_rate = learning_rate
        self.discount = discount
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient
        self.maximum_gradient_norm = maximum_gradient_norm
        self.minimum_observation_support = minimum_observation_support
        self.ood_tolerance = ood_tolerance
        self.initialization_seed = initialization_seed
        self.device = torch.device(device)
        fork_devices = (
            [self.device.index if self.device.index is not None else torch.cuda.current_device()]
            if self.device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(initialization_seed)
            self.model = _RecurrentActorCritic(observation_dimension, hidden_dimension).to(
                self.device
            )
        self.device = next(self.model.parameters()).device
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        resolved_limits = (
            ConstraintCosts(0.0, 0.0, 0.0) if constraint_limits is None else constraint_limits
        )
        self.lagrangian = ConstraintLagrangian(
            resolved_limits,
            learning_rate=lagrangian_learning_rate,
            maximum_multiplier=maximum_lagrange_multiplier,
            device=self.device,
        )
        self.observation_schema_sha256: str | None = None
        self.observation_support = 0
        self.observation_min = torch.full(
            (observation_dimension,), torch.inf, dtype=torch.float32, device=self.device
        )
        self.observation_max = torch.full(
            (observation_dimension,), -torch.inf, dtype=torch.float32, device=self.device
        )
        self.update_count = 0
        self._hidden: Tensor | None = None

    def parameters(self) -> Sequence[nn.Parameter]:
        return tuple(self.model.parameters())

    def to(self, device: torch.device | str) -> MaskedRecurrentPPO:
        """Move model, optimizer slots, duals, support and runtime state together."""

        requested = torch.device(device)
        self.model.to(requested)
        target = next(self.model.parameters()).device
        for parameter_state in self.optimizer.state.values():
            for name, value in tuple(parameter_state.items()):
                state_device = torch.device("cpu") if name == "step" else target
                parameter_state[name] = _state_to_device(value, state_device)
        self.lagrangian.to(target)
        self.observation_min = self.observation_min.to(target)
        self.observation_max = self.observation_max.to(target)
        if self._hidden is not None:
            self._hidden = self._hidden.to(target)
        self.device = target
        self._assert_device_consistency()
        return self

    @property
    def life_active(self) -> bool:
        return self._hidden is not None

    @property
    def recurrent_state(self) -> Tensor | None:
        return None if self._hidden is None else self._hidden.detach().clone()

    def restore_recurrent_state(self, state: Tensor | None) -> None:
        """Restore ephemeral GRU state for frozen-evaluation rollback only."""

        if state is None:
            self.end_life()
            return
        if state.shape != (1, self.hidden_dimension) or not state.is_floating_point():
            raise ValueError("PPO recurrent runtime state has an invalid shape or dtype")
        if not bool(torch.isfinite(state).all()):
            raise ValueError("PPO recurrent runtime state must be finite")
        self._hidden = state.detach().clone().to(device=self.device, dtype=torch.float32)

    def begin_life(self) -> None:
        self._hidden = torch.zeros(
            (1, self.hidden_dimension), dtype=torch.float32, device=self.device
        )

    def end_life(self) -> None:
        self._hidden = None

    def select(
        self,
        observation: DetachedObservation,
        legal_actions: Tensor,
        *,
        evaluation: bool,
        generator: torch.Generator | None = None,
    ) -> PPODecision:
        if self._hidden is None:
            raise RuntimeError("begin_life() must reset recurrent state before selection")
        self._validate_observation(observation)
        legal = _validate_legal_mask(legal_actions, "legal_actions").to(self.device)
        vector = observation.vector.to(device=self.device, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, value, next_hidden = self.model.step(vector, self._hidden)
            self._hidden = next_hidden.detach()
            masked_logits = logits.squeeze(0).masked_fill(~legal, torch.finfo(logits.dtype).min)
            probabilities = torch.softmax(masked_logits, dim=0)
            out_of_support = self._out_of_support(observation)
            if evaluation and out_of_support:
                selected_index = NOOP_INDEX
                fallback = True
                behavior_log_probability = 0.0
                reported_probabilities = {OptionKind.NOOP.value: 1.0}
            else:
                if evaluation:
                    selected_index = int(masked_logits.argmax().item())
                    behavior_log_probability = 0.0
                else:
                    selected_index = int(
                        torch.multinomial(probabilities, 1, generator=generator).item()
                    )
                    behavior_log_probability = float(
                        torch.log(probabilities[selected_index].clamp_min(1e-12)).item()
                    )
                fallback = False
                reported_probabilities = {
                    option.value: float(probabilities[index].item())
                    for index, option in enumerate(DEFAULT_OPTIONS)
                    if bool(legal[index])
                }
        return PPODecision(
            option=DEFAULT_OPTIONS[selected_index],
            behavior_log_probability=behavior_log_probability,
            value=float(value.item()),
            fallback_to_noop=fallback,
            out_of_support=out_of_support,
            policy_probabilities=reported_probabilities,
        )

    def update(
        self,
        rollouts: Sequence[FactualRollout],
        *,
        epochs: int = 4,
        minibatch_lives: int = 4,
        seed: int = 0,
    ) -> PPOUpdateStats:
        if self.life_active:
            raise RuntimeError("end the active life before updating recurrent PPO")
        if not rollouts:
            raise ValueError("PPO update requires at least one factual life")
        if epochs < 1 or minibatch_lives < 1 or seed < 0:
            raise ValueError("PPO update schedule is invalid")
        self._assert_device_consistency()
        self._validate_rollouts(rollouts)
        before = self.state_dict()
        try:
            prepared = tuple(self._prepare_life(rollout) for rollout in rollouts)
            rates = self._constraint_rates(rollouts)
            multipliers_before = self.lagrangian.multipliers.detach().clone()
            multipliers_for_update = self.lagrangian.update(rates)
            aggregates = self._optimize(
                prepared,
                multipliers_for_update,
                epochs=epochs,
                minibatch_lives=minibatch_lives,
                seed=seed,
            )
            self._record_support(rollouts)
            self.update_count += 1
            multipliers_after = self.lagrangian.multipliers.detach().clone()
            violations = rates - self.lagrangian.limits
            payload = {
                "controller_state_sha256": self.sha256(),
                "rollout_sha256": state_sha256(tuple(_rollout_payload(item) for item in rollouts)),
                "seed": seed,
                "epochs": epochs,
                "minibatch_lives": minibatch_lives,
            }
            return PPOUpdateStats(
                total_loss=aggregates["total_loss"],
                reward_policy_loss=aggregates["reward_policy_loss"],
                constraint_policy_loss=aggregates["constraint_policy_loss"],
                value_loss=aggregates["value_loss"],
                entropy=aggregates["entropy"],
                gradient_norm=aggregates["gradient_norm"],
                approximate_kl=aggregates["approximate_kl"],
                clip_fraction=aggregates["clip_fraction"],
                transitions=sum(len(item.steps) for item in rollouts),
                lives=len(rollouts),
                epochs=epochs,
                constraint_rates=_constraint_mapping(rates),
                constraint_violations=_constraint_mapping(violations),
                multipliers_before=_constraint_mapping(multipliers_before),
                multipliers_after=_constraint_mapping(multipliers_after),
                update_sha256=state_sha256(payload),
            )
        except Exception:
            self._load_validated_state(before)
            raise

    def assert_fresh_for_life(self) -> None:
        """Reject optimizer, support, dual or recurrent state from a prior life."""

        if self.optimizer.state:
            raise ValueError("fresh PPO optimizer cannot contain inherited slots")
        if self.recurrent_state is not None:
            raise ValueError("fresh PPO recurrent state must be reset")
        if (
            self.observation_support != 0
            or self.observation_schema_sha256 is not None
            or not bool(torch.isposinf(self.observation_min).all())
            or not bool(torch.isneginf(self.observation_max).all())
        ):
            raise ValueError("fresh PPO cannot contain an inherited support envelope")
        if self.update_count != 0 or self.lagrangian.update_count != 0:
            raise ValueError("fresh PPO update counters must start at zero")
        if bool(torch.count_nonzero(self.lagrangian.multipliers)):
            raise ValueError("fresh PPO Lagrange multipliers must start at zero")
        if any(parameter.grad is not None for parameter in self.model.parameters()):
            raise ValueError("fresh PPO parameters cannot contain inherited gradients")

    def heritable_state_dict(self) -> dict[str, object]:
        """Policy state only: never optimizer slots or ephemeral GRU hidden state."""

        full = self.state_dict()
        hyperparameters = dict(_mapping(full["hyperparameters"], "PPO hyperparameters"))
        del hyperparameters["initialization_seed"]
        return {
            "schema": PPO_HERITABLE_SCHEMA,
            "architecture": _portable_clone(full["architecture"]),
            "hyperparameters": _portable_clone(hyperparameters),
            "model": _portable_clone(full["model"]),
            "lagrangian": _portable_clone(full["lagrangian"]),
            "observation_schema_sha256": full["observation_schema_sha256"],
            "observation_support": full["observation_support"],
            "observation_min": _portable_clone(full["observation_min"]),
            "observation_max": _portable_clone(full["observation_max"]),
            "update_count": full["update_count"],
        }

    def load_heritable_state_dict(self, state: Mapping[str, object]) -> None:
        """Transactionally import policy state while preserving a fresh optimizer."""

        self.assert_fresh_for_life()
        expected = {
            "schema",
            "architecture",
            "hyperparameters",
            "model",
            "lagrangian",
            "observation_schema_sha256",
            "observation_support",
            "observation_min",
            "observation_max",
            "update_count",
        }
        if set(state) != expected or state["schema"] != PPO_HERITABLE_SCHEMA:
            raise ValueError("unsupported heritable PPO state")
        current = self.state_dict()
        if (
            dict(_mapping(state["architecture"], "heritable PPO architecture"))
            != current["architecture"]
        ):
            raise ValueError("heritable PPO architecture mismatch")
        current_hyperparameters = dict(_mapping(current["hyperparameters"], "PPO hyperparameters"))
        del current_hyperparameters["initialization_seed"]
        if (
            dict(_mapping(state["hyperparameters"], "heritable PPO hyperparameters"))
            != current_hyperparameters
        ):
            raise ValueError("heritable PPO hyperparameter mismatch")
        prepared = cast(dict[str, object], deep_clone_state(current))
        for name in (
            "model",
            "lagrangian",
            "observation_schema_sha256",
            "observation_support",
            "observation_min",
            "observation_max",
            "update_count",
        ):
            prepared[name] = deep_clone_state(state[name])
        self.load_state_dict(prepared)
        if self.optimizer.state or self.recurrent_state is not None:
            raise RuntimeError("PPO import polluted fresh optimizer or recurrent state")

    def heritable_sha256(self) -> str:
        return state_sha256(self.heritable_state_dict())

    def _prepare_life(self, rollout: FactualRollout) -> _PreparedLife:
        observations = torch.stack(
            [step.observation.vector for step in rollout.steps]
            + [rollout.steps[-1].next_observation.vector]
        ).to(device=self.device, dtype=torch.float32)
        with torch.no_grad():
            _, all_values = self.model.unroll(observations)
        values = all_values[:-1]
        next_values = all_values[1:]
        rewards = torch.tensor(
            [step.reward for step in rollout.steps], dtype=torch.float32, device=self.device
        )
        durations = torch.tensor(
            [step.duration for step in rollout.steps], dtype=torch.float32, device=self.device
        )
        terminals = torch.tensor(
            [step.terminal for step in rollout.steps], dtype=torch.bool, device=self.device
        )
        costs = torch.stack(
            [step.constraint_costs.as_tensor(device=self.device) for step in rollout.steps]
        )
        gae = duration_aware_gae(
            rewards=rewards,
            values=values,
            next_values=next_values,
            durations=durations,
            terminals=terminals,
            constraint_costs=costs,
            constraint_limits=self.lagrangian.limits,
            discount=self.discount,
            gae_lambda=self.gae_lambda,
        )
        return _PreparedLife(
            observations=observations[:-1],
            actions=torch.tensor(
                [DEFAULT_OPTIONS.index(step.deployed_action) for step in rollout.steps],
                dtype=torch.long,
                device=self.device,
            ),
            old_log_probabilities=torch.tensor(
                [step.behavior_log_probability for step in rollout.steps],
                dtype=torch.float32,
                device=self.device,
            ),
            legal_actions=torch.stack([step.legal_actions for step in rollout.steps]).to(
                self.device
            ),
            reward_advantages=gae.reward_advantages.detach(),
            reward_returns=gae.reward_returns.detach(),
            constraint_advantages=gae.constraint_advantages.detach(),
        )

    def _optimize(
        self,
        prepared: Sequence[_PreparedLife],
        multipliers: Tensor,
        *,
        epochs: int,
        minibatch_lives: int,
        seed: int,
    ) -> dict[str, float]:
        all_reward_advantages = torch.cat([life.reward_advantages for life in prepared])
        advantage_mean = all_reward_advantages.mean()
        advantage_std = all_reward_advantages.std(unbiased=False).clamp_min(1e-6)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        totals = {
            "total_loss": 0.0,
            "reward_policy_loss": 0.0,
            "constraint_policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "gradient_norm": 0.0,
            "approximate_kl": 0.0,
            "clip_fraction": 0.0,
        }
        minibatches = 0
        for _ in range(epochs):
            order = torch.randperm(len(prepared), generator=generator).tolist()
            for start in range(0, len(order), minibatch_lives):
                batch = [prepared[index] for index in order[start : start + minibatch_lives]]
                batch_values: list[Tensor] = []
                batch_log_probabilities: list[Tensor] = []
                batch_entropies: list[Tensor] = []
                for life in batch:
                    logits, values = self.model.unroll(life.observations)
                    masked_logits = logits.masked_fill(
                        ~life.legal_actions, torch.finfo(logits.dtype).min
                    )
                    log_probabilities = torch.log_softmax(masked_logits, dim=-1)
                    probabilities = torch.softmax(masked_logits, dim=-1)
                    selected = log_probabilities.gather(1, life.actions.unsqueeze(1)).squeeze(1)
                    entropy = -(
                        probabilities * log_probabilities.masked_fill(~life.legal_actions, 0.0)
                    ).sum(dim=-1)
                    batch_values.append(values)
                    batch_log_probabilities.append(selected)
                    batch_entropies.append(entropy)
                new_log_probabilities = torch.cat(batch_log_probabilities)
                old_log_probabilities = torch.cat([life.old_log_probabilities for life in batch])
                ratios = torch.exp(new_log_probabilities - old_log_probabilities)
                clipped_ratios = ratios.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
                reward_advantages = (
                    torch.cat([life.reward_advantages for life in batch]) - advantage_mean
                ) / advantage_std
                reward_surrogate = torch.minimum(
                    ratios * reward_advantages, clipped_ratios * reward_advantages
                ).mean()
                constraint_advantages = torch.cat([life.constraint_advantages for life in batch])
                constraint_surrogate = torch.maximum(
                    ratios.unsqueeze(1) * constraint_advantages,
                    clipped_ratios.unsqueeze(1) * constraint_advantages,
                ).mean(dim=0)
                constraint_policy_loss = torch.dot(multipliers, constraint_surrogate)
                values = torch.cat(batch_values)
                returns = torch.cat([life.reward_returns for life in batch])
                value_loss = 0.5 * (values - returns).square().mean()
                entropy = torch.cat(batch_entropies).mean()
                reward_policy_loss = -reward_surrogate
                total_loss = (
                    reward_policy_loss
                    + constraint_policy_loss
                    + self.value_coefficient * value_loss
                    - self.entropy_coefficient * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                torch.autograd.backward(total_loss)
                if any(
                    parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
                    for parameter in self.model.parameters()
                ):
                    raise FloatingPointError("recurrent PPO produced non-finite gradients")
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.maximum_gradient_norm, error_if_nonfinite=True
                )
                self.optimizer.step()
                with torch.no_grad():
                    log_ratio = new_log_probabilities - old_log_probabilities
                    approximate_kl = ((ratios - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratios - 1.0).abs() > self.clip_ratio).float().mean()
                observed = {
                    "total_loss": total_loss,
                    "reward_policy_loss": reward_policy_loss,
                    "constraint_policy_loss": constraint_policy_loss,
                    "value_loss": value_loss,
                    "entropy": entropy,
                    "gradient_norm": gradient_norm,
                    "approximate_kl": approximate_kl,
                    "clip_fraction": clip_fraction,
                }
                for name, value in observed.items():
                    scalar = float(value.detach().item())
                    if not math.isfinite(scalar):
                        raise FloatingPointError(f"non-finite PPO statistic: {name}")
                    totals[name] += scalar
                minibatches += 1
        if minibatches < 1:
            raise AssertionError("PPO optimizer did not execute a minibatch")
        return {name: value / minibatches for name, value in totals.items()}

    def _validate_rollouts(self, rollouts: Sequence[FactualRollout]) -> None:
        schema = rollouts[0].schema_sha256
        for rollout in rollouts:
            if rollout.observation_dimension != self.observation_dimension:
                raise ValueError("PPO rollout observation dimension mismatch")
            if rollout.schema_sha256 != schema:
                raise ValueError("PPO update cannot mix observation schemas")
        if self.observation_schema_sha256 is not None and schema != self.observation_schema_sha256:
            raise ValueError("PPO rollout differs from the established safe schema")

    def _validate_observation(self, observation: DetachedObservation) -> None:
        if observation.vector.numel() != self.observation_dimension:
            raise ValueError("PPO observation dimension mismatch")
        if (
            self.observation_schema_sha256 is not None
            and observation.schema_sha256 != self.observation_schema_sha256
        ):
            raise ValueError("PPO observation differs from the established safe schema")

    def _record_support(self, rollouts: Sequence[FactualRollout]) -> None:
        vectors = torch.stack(
            [step.observation.vector for rollout in rollouts for step in rollout.steps]
        ).to(device=self.device, dtype=torch.float32)
        schema = rollouts[0].schema_sha256
        if self.observation_schema_sha256 is None:
            self.observation_schema_sha256 = schema
        elif self.observation_schema_sha256 != schema:
            raise ValueError("cannot merge a different observation schema into support")
        self.observation_min.copy_(torch.minimum(self.observation_min, vectors.min(dim=0).values))
        self.observation_max.copy_(torch.maximum(self.observation_max, vectors.max(dim=0).values))
        self.observation_support += vectors.shape[0]

    def _out_of_support(self, observation: DetachedObservation) -> bool:
        if self.observation_support < self.minimum_observation_support:
            return True
        vector = observation.vector.to(device=self.device, dtype=torch.float32)
        observed_range = (self.observation_max - self.observation_min).clamp_min(1e-6)
        tolerance = self.ood_tolerance * observed_range + 1e-6
        return bool(
            (
                (vector < self.observation_min - tolerance)
                | (vector > self.observation_max + tolerance)
            )
            .any()
            .item()
        )

    def _constraint_rates(self, rollouts: Sequence[FactualRollout]) -> Tensor:
        total_cost = torch.zeros(
            len(CONSTRAINT_KINDS), dtype=torch.float64, device=self.device
        )
        total_duration = 0
        for rollout in rollouts:
            for step in rollout.steps:
                total_cost.add_(
                    step.constraint_costs.as_tensor(device=self.device).to(torch.float64)
                )
                total_duration += step.duration
        return (total_cost / total_duration).to(torch.float32)

    def _assert_device_consistency(self) -> None:
        tensors = [
            *self.model.parameters(),
            self.lagrangian.limits,
            self.lagrangian.multipliers,
            self.observation_min,
            self.observation_max,
        ]
        if self._hidden is not None:
            tensors.append(self._hidden)
        optimizer_device_mismatch = False
        for parameter_state in self.optimizer.state.values():
            for name, value in parameter_state.items():
                expected = torch.device("cpu") if name == "step" else self.device
                optimizer_device_mismatch = optimizer_device_mismatch or any(
                    tensor.device != expected for tensor in _state_tensors(value)
                )
        if self.lagrangian.device != self.device or any(
            tensor.device != self.device for tensor in tensors
        ) or optimizer_device_mismatch:
            raise RuntimeError("masked recurrent PPO state spans multiple devices")

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": PPO_STATE_SCHEMA,
            "architecture": {
                "observation_dimension": self.observation_dimension,
                "hidden_dimension": self.hidden_dimension,
                "options": [option.value for option in DEFAULT_OPTIONS],
            },
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "discount": self.discount,
                "gae_lambda": self.gae_lambda,
                "clip_ratio": self.clip_ratio,
                "entropy_coefficient": self.entropy_coefficient,
                "value_coefficient": self.value_coefficient,
                "maximum_gradient_norm": self.maximum_gradient_norm,
                "minimum_observation_support": self.minimum_observation_support,
                "ood_tolerance": self.ood_tolerance,
                "initialization_seed": self.initialization_seed,
            },
            "model": _portable_clone(self.model.state_dict()),
            "optimizer": _portable_clone(self.optimizer.state_dict()),
            "lagrangian": _portable_clone(self.lagrangian.state_dict()),
            "observation_schema_sha256": self.observation_schema_sha256,
            "observation_support": self.observation_support,
            "observation_min": self.observation_min.detach().cpu().clone(),
            "observation_max": self.observation_max.detach().cpu().clone(),
            "update_count": self.update_count,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        before = self.state_dict()
        try:
            self._load_validated_state(state)
        except Exception:
            self._load_validated_state(before)
            raise

    def _load_validated_state(self, state: Mapping[str, object]) -> None:
        expected = {
            "schema",
            "architecture",
            "hyperparameters",
            "model",
            "optimizer",
            "lagrangian",
            "observation_schema_sha256",
            "observation_support",
            "observation_min",
            "observation_max",
            "update_count",
        }
        if set(state) != expected or state["schema"] != PPO_STATE_SCHEMA:
            raise ValueError("unsupported masked recurrent PPO state")
        if (
            dict(_mapping(state["architecture"], "PPO architecture"))
            != self.state_dict()["architecture"]
        ):
            raise ValueError("masked recurrent PPO architecture mismatch")
        if (
            dict(_mapping(state["hyperparameters"], "PPO hyperparameters"))
            != self.state_dict()["hyperparameters"]
        ):
            raise ValueError("masked recurrent PPO hyperparameter mismatch")
        model_state = _mapping(state["model"], "PPO model")
        _validate_finite_state(model_state, "PPO model")
        optimizer_state = _mapping(state["optimizer"], "PPO optimizer")
        _validate_finite_state(optimizer_state, "PPO optimizer")
        lagrangian_state = _mapping(state["lagrangian"], "PPO Lagrangian")
        support = _integer(state["observation_support"], "observation support")
        update_count = _integer(state["update_count"], "PPO update count")
        if support < 0 or update_count < 0:
            raise ValueError("PPO counters cannot be negative")
        observation_min = _tensor(state["observation_min"], "observation minimum")
        observation_max = _tensor(state["observation_max"], "observation maximum")
        expected_shape = (self.observation_dimension,)
        if observation_min.shape != expected_shape or observation_max.shape != expected_shape:
            raise ValueError("PPO support envelope shape mismatch")
        raw_schema = state["observation_schema_sha256"]
        if raw_schema is not None and not isinstance(raw_schema, str):
            raise TypeError("observation schema digest must be a string or None")
        schema = raw_schema
        if support == 0:
            if (
                schema is not None
                or not bool(torch.isposinf(observation_min).all())
                or not bool(torch.isneginf(observation_max).all())
            ):
                raise ValueError("empty support must use canonical envelope sentinels")
        else:
            _validate_sha256(schema, "observation schema")
            if not bool(torch.isfinite(observation_min).all()) or not bool(
                torch.isfinite(observation_max).all()
            ):
                raise ValueError("populated support envelope must be finite")
            if bool((observation_min > observation_max).any()):
                raise ValueError("PPO support envelope is inverted")

        self.model.load_state_dict(cast(Mapping[str, Any], model_state), strict=True)
        self.optimizer.load_state_dict(cast(dict[str, Any], dict(optimizer_state)))
        self.lagrangian.load_state_dict(lagrangian_state)
        self.observation_schema_sha256 = schema
        self.observation_support = support
        self.observation_min.copy_(observation_min.to(self.observation_min))
        self.observation_max.copy_(observation_max.to(self.observation_max))
        self.update_count = update_count
        self.end_life()

    def sha256(self) -> str:
        return state_sha256(self.state_dict())


def _validate_legal_mask(mask: Tensor, name: str) -> Tensor:
    if mask.shape != (len(DEFAULT_OPTIONS),):
        raise ValueError(f"{name} has an invalid shape")
    if mask.dtype is not torch.bool:
        raise TypeError(f"{name} must use torch.bool")
    if not bool(mask[NOOP_INDEX]):
        raise ValueError(f"{name} must keep NOOP legal")
    return mask.detach().clone()


def _constraint_mapping(values: Tensor) -> dict[str, float]:
    detached = values.detach().cpu()
    return {
        kind.value: float(detached[index].item()) for index, kind in enumerate(CONSTRAINT_KINDS)
    }


def _rollout_payload(rollout: FactualRollout) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "observation": step.observation.vector,
            "observation_schema": step.observation.schema_sha256,
            "next_observation": step.next_observation.vector,
            "deployed_action": step.deployed_action.value,
            "behavior_log_probability": step.behavior_log_probability,
            "reward": step.reward,
            "duration": step.duration,
            "terminal": step.terminal,
            "legal_actions": step.legal_actions,
            "next_legal_actions": step.next_legal_actions,
            "constraint_costs": step.constraint_costs.to_dict(),
        }
        for step in rollout.steps
    )


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings")
    return cast(Mapping[str, object], value)


def _tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor")
    return value.detach().clone()


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _validate_sha256(value: str | None, name: str) -> None:
    if (
        value is None
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _validate_finite_state(value: object, name: str) -> None:
    if isinstance(value, Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} contains non-finite tensors")
    elif isinstance(value, Mapping):
        for child in value.values():
            _validate_finite_state(child, name)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _validate_finite_state(child, name)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} contains non-finite scalars")


def _state_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _state_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_state_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_state_to_device(item, device) for item in value]
    return value


def _state_tensors(value: object) -> list[Tensor]:
    if isinstance(value, Tensor):
        return [value]
    if isinstance(value, Mapping):
        return [tensor for item in value.values() for tensor in _state_tensors(item)]
    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in _state_tensors(item)]
    return []


def _portable_clone(value: Any) -> Any:
    cloned = deep_clone_state(value)
    if isinstance(cloned, Tensor):
        return cloned.detach().cpu()
    if isinstance(cloned, dict):
        return {key: _portable_clone(item) for key, item in cloned.items()}
    if isinstance(cloned, tuple):
        return tuple(_portable_clone(item) for item in cloned)
    if isinstance(cloned, list):
        return [_portable_clone(item) for item in cloned]
    return copy.deepcopy(cloned)
