"""Auditable, policy-agnostic lifetime runner for the six-family ecology.

This module is deliberately separate from the historical synthetic runner.  It
uses only TRAIN and INTERNAL_DEVELOPMENT exposures, creates a new phenotype and
optimizer for every life, and carries state through the typed lineage boundary.
The resulting artifact is retrospective and hypothesis-generating only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Protocol, cast, runtime_checkable

import torch
from neurodev_phase5sol.primitives import PrimitiveBatch
from torch import Tensor, nn
from torch.nn import functional

from .contracts import (
    MODEL_DIMENSION,
    EpisodicMemoryState,
    SkillKind,
    batch_layout,
)
from .controller import (
    DEFAULT_OPTIONS,
    NOOP_ACTION_ID,
    CandidateAction,
    CausalContextualBandit,
    DetachedObservation,
    DiscreteCQLController,
    OptionKind,
    OptionTransition,
)
from .ecology import (
    EcologyExposure,
    EcologyFamily,
    FreshEcologyInterface,
    RetrospectiveEcologySuite,
    RLEnvironmentProtocol,
    RLPolicyProtocol,
    build_retrospective_ecology,
    collect_transition_stream,
    counterbalanced_schedule,
    load_allowed_supervised_split,
    make_fresh_interface,
)
from .genome import GenomeExpression, LearnedGenome
from .lineage import (
    LINEAGE_SCHEMA,
    DeduplicatedReplay,
    FreshLifeTargets,
    InheritancePolicy,
    LineageBundle,
    LineageCondition,
    RegulatoryDNAHolder,
    export_lineage,
    import_lineage,
)
from .meta_controller import (
    ConstraintCosts,
    FactualPPOStep,
    FactualRollout,
    MaskedRecurrentPPO,
)
from .phenotype import ImplantationPlan
from .regulatory_dna import RegulatoryDNA
from .transactions import capture_rng_state, deep_clone_state, restore_rng_state, state_sha256

LIFETIME_RUN_SCHEMA: Final = "phase5-sol1-ecology-lifetimes-v1"
LIFETIME_BATCH_SCHEMA: Final = "phase5-sol1-ecology-lifetime-batch-v1"
CONTROLLER_ADAPTER_SCHEMA: Final = "phase5-sol1-lifetime-controller-adapter-v1"
SEED_DERIVATION_SCHEMA: Final = "phase5-sol1-lifetime-seeds-v1"
CONTROLLER_OBSERVATION_FEATURES: Final = (
    "age_fraction",
    "constraint_pressure",
    "current_loss",
    "ema_loss",
    "gradient_norm",
    "loss_slope",
    "plan_fraction",
    "resource_fraction",
)


class LifetimeControllerKind(StrEnum):
    NOOP_SAFE = "NOOP_SAFE"
    FIXED_DNA = "FIXED_DNA"
    CAUSAL_BANDIT = "CAUSAL_BANDIT"
    DISCRETE_CQL = "DISCRETE_CQL"
    MASKED_RECURRENT_PPO = "MASKED_RECURRENT_PPO"


@dataclass(frozen=True, slots=True)
class EcologyLifetimeBatch:
    """One legal materialised batch with paired, auditable sample indices."""

    family: EcologyFamily
    exposure: EcologyExposure
    observations: Tensor
    targets: Tensor
    sample_indices: Tensor
    source_sha256: str
    valid: Tensor | None = None
    schema: str = LIFETIME_BATCH_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != LIFETIME_BATCH_SCHEMA:
            raise ValueError("unsupported lifetime batch schema")
        if not isinstance(self.exposure, EcologyExposure):
            raise PermissionError("only TRAIN and INTERNAL_DEVELOPMENT are legal")
        if self.observations.ndim not in {2, 3} or self.observations.shape[0] < 1:
            raise ValueError("lifetime observations must be a non-empty batch")
        if not self.observations.is_floating_point() or not bool(
            torch.isfinite(self.observations).all()
        ):
            raise ValueError("lifetime observations must be finite and floating")
        count = self.observations.shape[0]
        if self.targets.shape != (count,) or self.targets.dtype is not torch.long:
            raise ValueError("lifetime targets must be int64 and align with observations")
        if self.sample_indices.shape != (count,) or self.sample_indices.dtype is not torch.long:
            raise ValueError("sample indices must be int64 and align with observations")
        _validate_sha256(self.source_sha256, "lifetime source")
        if self.valid is not None:
            if (
                self.observations.ndim != 3
                or self.valid.shape != self.observations.shape[:2]
                or self.valid.dtype is not torch.bool
            ):
                raise ValueError("sequence validity must be boolean [batch, tokens]")
            if not bool(self.valid.any(dim=1).all()):
                raise ValueError("every sequence requires at least one valid token")
            object.__setattr__(self, "valid", self.valid.detach().clone())
        object.__setattr__(self, "observations", self.observations.detach().clone())
        object.__setattr__(self, "targets", self.targets.detach().clone())
        object.__setattr__(self, "sample_indices", self.sample_indices.detach().clone())

    @property
    def batch_size(self) -> int:
        return int(self.targets.numel())

    def clone(self) -> EcologyLifetimeBatch:
        return EcologyLifetimeBatch(
            family=self.family,
            exposure=self.exposure,
            observations=self.observations,
            targets=self.targets,
            sample_indices=self.sample_indices,
            source_sha256=self.source_sha256,
            valid=self.valid,
        )


@runtime_checkable
class LifetimeDataFactory(Protocol):
    def batches(
        self,
        family: EcologyFamily,
        exposure: EcologyExposure,
        *,
        seed: int,
    ) -> tuple[EcologyLifetimeBatch, ...]: ...

    def provenance(self) -> Mapping[str, object]: ...


class EcologyInterfaceFactory(Protocol):
    def __call__(self, family: EcologyFamily, seed: int) -> FreshEcologyInterface: ...


def default_interface_factory(family: EcologyFamily, seed: int) -> FreshEcologyInterface:
    return make_fresh_interface(family, seed=seed)


class _RandomEnvironmentPolicy:
    def __call__(self, observation: Tensor, action_count: int, generator: torch.Generator) -> int:
        del observation
        return int(torch.randint(action_count, (1,), generator=generator).item())


class RetrospectiveLifetimeDataFactory:
    """Optional bridge from the pinned real ecology to lifetime batches."""

    def __init__(
        self,
        suite: RetrospectiveEcologySuite,
        *,
        environment_factories: Mapping[EcologyFamily, Callable[[], RLEnvironmentProtocol]],
        batch_size: int = 64,
        train_episodes: int = 8,
        development_episodes: int = 4,
        environment_policy: RLPolicyProtocol | None = None,
    ) -> None:
        if batch_size < 1 or train_episodes < 1 or development_episodes < 1:
            raise ValueError("real ecology batching parameters must be positive")
        expected_rl = {EcologyFamily.CARTPOLE, EcologyFamily.ACROBOT}
        if set(environment_factories) != expected_rl:
            raise ValueError("real ecology requires exactly both RL environment factories")
        self.suite = suite
        self.environment_factories = dict(environment_factories)
        self.batch_size = batch_size
        self.train_episodes = train_episodes
        self.development_episodes = development_episodes
        self.environment_policy = (
            _RandomEnvironmentPolicy() if environment_policy is None else environment_policy
        )
        self._cache: dict[
            tuple[EcologyFamily, EcologyExposure, int], tuple[EcologyLifetimeBatch, ...]
        ] = {}

    @classmethod
    def from_paths(
        cls,
        data_root: Path,
        rl_config_root: Path,
        *,
        environment_factories: Mapping[EcologyFamily, Callable[[], RLEnvironmentProtocol]],
        verify_prepared: bool = True,
        batch_size: int = 64,
        train_episodes: int = 8,
        development_episodes: int = 4,
        environment_policy: RLPolicyProtocol | None = None,
    ) -> RetrospectiveLifetimeDataFactory:
        suite = build_retrospective_ecology(
            data_root, rl_config_root, verify_prepared=verify_prepared
        )
        return cls(
            suite,
            environment_factories=environment_factories,
            batch_size=batch_size,
            train_episodes=train_episodes,
            development_episodes=development_episodes,
            environment_policy=environment_policy,
        )

    def batches(
        self,
        family: EcologyFamily,
        exposure: EcologyExposure,
        *,
        seed: int,
    ) -> tuple[EcologyLifetimeBatch, ...]:
        _validate_seed(seed)
        if not isinstance(exposure, EcologyExposure):
            raise PermissionError("only TRAIN and INTERNAL_DEVELOPMENT are legal")
        key = (family, exposure, seed)
        if key not in self._cache:
            self._cache[key] = self._materialize(family, exposure, seed)
        return tuple(batch.clone() for batch in self._cache[key])

    def _materialize(
        self, family: EcologyFamily, exposure: EcologyExposure, seed: int
    ) -> tuple[EcologyLifetimeBatch, ...]:
        supervised = {audit.spec.family: audit for audit in self.suite.supervised}
        if family in supervised:
            dataset = load_allowed_supervised_split(supervised[family], exposure)
            generator = torch.Generator().manual_seed(seed)
            indices = torch.randperm(len(dataset), generator=generator)
            batches: list[EcologyLifetimeBatch] = []
            for start in range(0, len(dataset), self.batch_size):
                selected = indices[start : start + self.batch_size]
                rows = [dataset[int(index.item())] for index in selected]
                batches.append(
                    EcologyLifetimeBatch(
                        family=family,
                        exposure=exposure,
                        observations=torch.stack([row[0] for row in rows]),
                        targets=torch.stack([row[1] for row in rows]),
                        sample_indices=selected,
                        source_sha256=dataset.dataset_sha256,
                    )
                )
            return tuple(batches)

        rl_audits = {audit.spec.family: audit for audit in self.suite.reinforcement_learning}
        audit = rl_audits[family]
        episodes = (
            self.train_episodes if exposure is EcologyExposure.TRAIN else self.development_episodes
        )
        stream = collect_transition_stream(
            self.environment_factories[family],
            self.environment_policy,
            audit.spec,
            exposure=exposure,
            episodes=episodes,
            seed=seed,
        )
        if family is EcologyFamily.CARTPOLE:
            observations = stream.observations()
            valid: Tensor | None = None
        else:
            observations, valid = stream.sequence_windows()
        targets = torch.tensor([record.action for record in stream.records], dtype=torch.long)
        order = torch.randperm(len(stream), generator=torch.Generator().manual_seed(seed))
        batches = []
        for start in range(0, len(stream), self.batch_size):
            selected = order[start : start + self.batch_size]
            batches.append(
                EcologyLifetimeBatch(
                    family=family,
                    exposure=exposure,
                    observations=observations.index_select(0, selected),
                    targets=targets.index_select(0, selected),
                    sample_indices=selected,
                    source_sha256=stream.stream_sha256,
                    valid=None if valid is None else valid.index_select(0, selected),
                )
            )
        return tuple(batches)

    def provenance(self) -> Mapping[str, object]:
        return {
            "factory": type(self).__name__,
            "suite": self.suite.to_dict(),
            "batch_size": self.batch_size,
            "train_episodes": self.train_episodes,
            "development_episodes": self.development_episodes,
            "rl_metric": "INTERNAL_ACTION_PREDICTION_ACCURACY",
            "confirmatory": False,
        }


@dataclass(frozen=True, slots=True)
class FreshBodyOutput:
    hidden: Tensor
    next_memory: EpisodicMemoryState | None
    expressions: tuple[GenomeExpression, ...]


class FreshLifetimeBody(nn.Module):
    """Per-life body; it never enters a lineage bundle."""

    def __init__(self, *, bottleneck_dimension: int = 16) -> None:
        super().__init__()
        if not 1 <= bottleneck_dimension < MODEL_DIMENSION:
            raise ValueError("fresh body bottleneck is outside the fixed ABI")
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.down = nn.Linear(MODEL_DIMENSION, bottleneck_dimension)
        self.up = nn.Linear(bottleneck_dimension, MODEL_DIMENSION)

    def forward(
        self,
        batch: PrimitiveBatch,
        genome: LearnedGenome,
        plan: ImplantationPlan,
        memory: EpisodicMemoryState | None,
    ) -> FreshBodyOutput:
        genome.dna.assert_plan(plan.skills, batch)
        valid = batch.valid.unsqueeze(-1)
        body_delta = self.up(functional.silu(self.down(self.norm(batch.values))))
        working = batch.with_values(torch.where(valid, batch.values + body_delta, batch.values))
        expressions: list[GenomeExpression] = []
        current_memory = memory
        for kind in plan.skills:
            expression = genome.express(
                kind,
                working,
                current_memory if kind is SkillKind.GATED_MEMORY else None,
            )
            working = working.with_values(
                torch.where(
                    valid,
                    working.values + expression.expressed_delta,
                    working.values,
                )
            )
            expressions.append(expression)
            if expression.next_memory is not None:
                current_memory = expression.next_memory
        return FreshBodyOutput(working.values, current_memory, tuple(expressions))


class _FreshPhenotypeEnvelope(nn.Module):
    def __init__(self, body: FreshLifetimeBody, interface: FreshEcologyInterface) -> None:
        super().__init__()
        self.body = body
        self.interface = interface


@dataclass(frozen=True, slots=True)
class EcologyLifetimeConfig:
    acquisition_steps: int = 2
    recovery_steps: int = 2
    learning_rate: float = 1e-3
    controller_learning_rate: float = 3e-4
    ppo_epochs: int = 2
    ppo_minibatch_lives: int = 1
    maximum_gradient_norm: float = 2.0
    controller_minimum_support: int = 2
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.acquisition_steps < 1 or self.recovery_steps < 1:
            raise ValueError("lifetime train/recovery steps must be positive")
        positive = (
            self.learning_rate,
            self.controller_learning_rate,
            self.maximum_gradient_norm,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("lifetime optimization scales must be finite and positive")
        if self.ppo_epochs < 1 or self.ppo_minibatch_lives < 1:
            raise ValueError("PPO schedule must be positive")
        if self.controller_minimum_support < 1 or not self.device:
            raise ValueError("controller support/device configuration is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "acquisition_steps": self.acquisition_steps,
            "recovery_steps": self.recovery_steps,
            "learning_rate": self.learning_rate,
            "controller_learning_rate": self.controller_learning_rate,
            "ppo_epochs": self.ppo_epochs,
            "ppo_minibatch_lives": self.ppo_minibatch_lives,
            "maximum_gradient_norm": self.maximum_gradient_norm,
            "controller_minimum_support": self.controller_minimum_support,
            "device": self.device,
        }


@dataclass(frozen=True, slots=True)
class EcologyLifetimeArtifact:
    payload: dict[str, object]
    artifact_sha256: str

    def __post_init__(self) -> None:
        _validate_sha256(self.artifact_sha256, "lifetime artifact")
        if _json_sha256(self.payload) != self.artifact_sha256:
            raise ValueError("lifetime artifact hash mismatch")
        _assert_json_primitive(self.payload)

    @classmethod
    def create(cls, payload: Mapping[str, object]) -> EcologyLifetimeArtifact:
        detached = copy.deepcopy(dict(payload))
        _assert_json_primitive(detached)
        return cls(detached, _json_sha256(detached))

    def to_dict(self) -> dict[str, object]:
        return {**copy.deepcopy(self.payload), "artifact_sha256": self.artifact_sha256}


@dataclass(frozen=True, slots=True)
class DevelopmentDecision:
    option: OptionKind
    behavior_log_probability: float
    behavior_propensity: float
    fallback_to_noop: bool
    out_of_support: bool

    def __post_init__(self) -> None:
        if not math.isfinite(self.behavior_log_probability):
            raise ValueError("development decision log-probability must be finite")
        if not 0.0 < self.behavior_propensity <= 1.0:
            raise ValueError("development behavior propensity must lie in (0, 1]")


@runtime_checkable
class LifetimeControllerProtocol(Protocol):
    kind: LifetimeControllerKind

    def begin_life(self) -> None: ...

    def decide(
        self,
        observation: DetachedObservation,
        legal_actions: Tensor,
        *,
        plan_fraction: float,
        generator: torch.Generator,
    ) -> DevelopmentDecision: ...

    def record(self, step: FactualPPOStep) -> None: ...

    def finish_life(self, *, seed: int) -> Mapping[str, object]: ...

    def state_sha256(self) -> str: ...


class _LifetimeControllerAdapter:
    """One adapter surface for safe baselines and all three learned controllers."""

    def __init__(
        self,
        kind: LifetimeControllerKind,
        *,
        observation_dimension: int,
        config: EcologyLifetimeConfig,
        initialization_seed: int,
        device: torch.device,
    ) -> None:
        self.kind = kind
        self.observation_dimension = observation_dimension
        self.config = config
        self.device = device
        self.bandit: CausalContextualBandit | None = None
        self.cql: DiscreteCQLController | None = None
        self.ppo: MaskedRecurrentPPO | None = None
        self.replay = DeduplicatedReplay()
        self.cql_optimizer: torch.optim.Optimizer | None = None
        self._life_steps: list[FactualPPOStep] = []
        self._cql_behavior_support: Tensor | None = None
        if kind is LifetimeControllerKind.CAUSAL_BANDIT:
            self.bandit = CausalContextualBandit(
                observation_dimension,
                3,
                device=device,
            )
        elif kind is LifetimeControllerKind.DISCRETE_CQL:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(initialization_seed)
                self.cql = DiscreteCQLController(
                    observation_dimension,
                    hidden_dimension=24,
                    ensemble_size=2,
                    minimum_action_support=1,
                    minimum_observation_support=config.controller_minimum_support,
                ).to(device)
            self.cql_optimizer = torch.optim.Adam(
                self.cql.q_heads.parameters(), lr=config.controller_learning_rate
            )
        elif kind is LifetimeControllerKind.MASKED_RECURRENT_PPO:
            self.ppo = MaskedRecurrentPPO(
                observation_dimension,
                hidden_dimension=24,
                learning_rate=config.controller_learning_rate,
                constraint_limits=ConstraintCosts(0.05, 0.75, 0.25),
                minimum_observation_support=config.controller_minimum_support,
                initialization_seed=initialization_seed,
                device=device,
            )

    @property
    def extra_optimizers(self) -> tuple[torch.optim.Optimizer, ...]:
        return () if self.cql_optimizer is None else (self.cql_optimizer,)

    def begin_life(self) -> None:
        if self._life_steps:
            raise RuntimeError("controller still contains an unfinished factual life")
        if self.cql is not None:
            # This is behavior-policy support, not learned Q support.  It starts from
            # the inherited factual counts and is advanced immediately after each
            # deployed action so an unsupported CQL policy cannot remain trapped in
            # its fail-safe NOOP forever.
            self._cql_behavior_support = self.cql.action_support.detach().cpu().clone()
        if self.ppo is not None:
            self.ppo.begin_life()

    def decide(
        self,
        observation: DetachedObservation,
        legal_actions: Tensor,
        *,
        plan_fraction: float,
        generator: torch.Generator,
    ) -> DevelopmentDecision:
        legal = _legal_mask(legal_actions)
        if self.kind is LifetimeControllerKind.NOOP_SAFE:
            return DevelopmentDecision(OptionKind.NOOP, 0.0, 1.0, True, False)
        if self.kind is LifetimeControllerKind.FIXED_DNA:
            express_index = DEFAULT_OPTIONS.index(OptionKind.EXPRESS)
            option = OptionKind.EXPRESS if bool(legal[express_index]) else OptionKind.NOOP
            return DevelopmentDecision(
                option,
                0.0,
                1.0,
                option is OptionKind.NOOP,
                False,
            )
        if self.bandit is not None:
            candidates = tuple(
                CandidateAction(
                    action_id=(NOOP_ACTION_ID if option is OptionKind.NOOP else option.value),
                    option=option,
                    features=torch.tensor(
                        (
                            index / max(len(DEFAULT_OPTIONS) - 1, 1),
                            plan_fraction,
                            float(
                                option
                                in {OptionKind.EXPRESS, OptionKind.PRUNE, OptionKind.ROLLBACK}
                            ),
                        ),
                        dtype=torch.float32,
                    ),
                    legal=bool(legal[index]),
                )
                for index, option in enumerate(DEFAULT_OPTIONS)
            )
            decision = self.bandit.select(
                observation, candidates, exploratory=True, generator=generator
            )
            selected = next(
                candidate.option
                for candidate in candidates
                if candidate.action_id == decision.action_id
            )
            return DevelopmentDecision(
                selected,
                math.log(max(decision.propensity, 1e-12)),
                decision.propensity,
                decision.fallback_to_noop,
                False,
            )
        if self.cql is not None:
            cql_decision = self.cql.select(observation, legal.to(self.device))
            if self._cql_behavior_support is None:
                raise RuntimeError("CQL behavior policy used outside an active life")
            legal_indices = [
                index for index in range(len(DEFAULT_OPTIONS)) if bool(legal[index])
            ]
            under_supported = [
                index
                for index in legal_indices
                if int(self._cql_behavior_support[index].item())
                < self.cql.minimum_action_support
            ]
            if cql_decision.out_of_support or under_supported:
                pool = under_supported or legal_indices
                minimum_count = min(
                    int(self._cql_behavior_support[index].item()) for index in pool
                )
                least_supported = [
                    index
                    for index in pool
                    if int(self._cql_behavior_support[index].item()) == minimum_count
                ]
                sampled = int(
                    torch.randint(
                        len(least_supported),
                        (1,),
                        generator=generator,
                        device=self.device,
                    ).item()
                )
                selected_index = least_supported[sampled]
                propensity = 1.0 / len(least_supported)
                self._cql_behavior_support[selected_index].add_(1)
                selected = DEFAULT_OPTIONS[selected_index]
                return DevelopmentDecision(
                    selected,
                    math.log(propensity),
                    propensity,
                    selected is OptionKind.NOOP,
                    cql_decision.out_of_support,
                )
            selected_index = DEFAULT_OPTIONS.index(cql_decision.option)
            self._cql_behavior_support[selected_index].add_(1)
            return DevelopmentDecision(
                cql_decision.option,
                0.0,
                1.0,
                cql_decision.fallback_to_noop,
                cql_decision.out_of_support,
            )
        if self.ppo is not None:
            ppo_decision = self.ppo.select(
                observation,
                legal.to(self.device),
                evaluation=False,
                generator=generator,
            )
            propensity = math.exp(ppo_decision.behavior_log_probability)
            return DevelopmentDecision(
                ppo_decision.option,
                ppo_decision.behavior_log_probability,
                propensity,
                ppo_decision.fallback_to_noop,
                ppo_decision.out_of_support,
            )
        raise AssertionError("unreachable controller kind")

    def record(self, step: FactualPPOStep) -> None:
        self._life_steps.append(step)

    def finish_life(self, *, seed: int) -> Mapping[str, object]:
        if not self._life_steps:
            raise ValueError("a controller life requires factual transitions")
        if not self._life_steps[-1].terminal:
            raise ValueError("the final controller transition must terminate its life")
        result: dict[str, object] = {
            "kind": self.kind.value,
            "factual_transitions": len(self._life_steps),
            "update_mode": "STATELESS",
        }
        if self.bandit is not None:
            result["update_mode"] = "PAIRED_CAUSAL_EVIDENCE_REQUIRED_NOT_FABRICATED"
            result["updated"] = False
        elif self.cql is not None:
            assert self.cql_optimizer is not None
            transitions = tuple(_cql_transition(step) for step in self._life_steps)
            replay_before = len(self.replay)
            newly_added = self.replay.extend(transitions)
            replay_batch = self.replay.transitions
            action_support_before = self.cql.action_support.detach().clone()
            observation_support_before = self.cql.observation_support.detach().clone()
            stats = self.cql.update_batch(
                replay_batch,
                self.cql_optimizer,
                max_gradient_norm=self.config.maximum_gradient_norm,
            )
            # update_batch learns from the complete inherited replay, but support is
            # factual exposure count and therefore advances only for this life.  Old
            # replay entries must not be counted again on every descendant life.
            with torch.no_grad():
                self.cql.action_support.copy_(action_support_before)
                self.cql.observation_support.copy_(observation_support_before)
                self.cql.observation_support.add_(len(transitions))
                for transition in transitions:
                    self.cql.action_support[
                        DEFAULT_OPTIONS.index(transition.action)
                    ].add_(1)
            result.update(
                {
                    "update_mode": "FACTUAL_DISCRETE_CQL",
                    "updated": True,
                    "loss": stats.loss,
                    "temporal_difference_loss": stats.temporal_difference_loss,
                    "conservative_penalty": stats.conservative_penalty,
                    "mean_importance_weight": stats.mean_importance_weight,
                    "replay_size": len(self.replay),
                    "replay_size_before_life": replay_before,
                    "current_life_transitions": len(transitions),
                    "new_unique_replay_transitions": newly_added,
                    "replay_transitions_used": len(replay_batch),
                    "inherited_replay_used": replay_before > 0,
                    "behavior_policy": (
                        "LEAST_SUPPORTED_ABI_LEGAL_BOOTSTRAP_THEN_CQL_LCB_WITH_NOOP_FALLBACK"
                    ),
                }
            )
        elif self.ppo is not None:
            self.ppo.end_life()
            rollout = FactualRollout(tuple(self._life_steps))
            ppo_stats = self.ppo.update(
                (rollout,),
                epochs=self.config.ppo_epochs,
                minibatch_lives=self.config.ppo_minibatch_lives,
                seed=seed,
            )
            result.update(
                {
                    "update_mode": "FACTUAL_MASKED_RECURRENT_PPO",
                    "updated": True,
                    "total_loss": ppo_stats.total_loss,
                    "reward_policy_loss": ppo_stats.reward_policy_loss,
                    "constraint_policy_loss": ppo_stats.constraint_policy_loss,
                    "value_loss": ppo_stats.value_loss,
                    "entropy": ppo_stats.entropy,
                    "gradient_norm": ppo_stats.gradient_norm,
                    "constraint_rates": ppo_stats.constraint_rates,
                    "multipliers_after": ppo_stats.multipliers_after,
                    "update_sha256": ppo_stats.update_sha256,
                    "recurrent_state_reset": self.ppo.recurrent_state is None,
                }
            )
        else:
            result["updated"] = False
        self._life_steps.clear()
        self._cql_behavior_support = None
        return result

    def state_sha256(self) -> str:
        if self.bandit is not None:
            state: object = self.bandit.state_dict()
        elif self.cql is not None:
            state = {
                "controller": self.cql.state_dict(),
                "replay": self.replay.state_dict(),
            }
        elif self.ppo is not None:
            state = self.ppo.state_dict()
        else:
            state = {"schema": CONTROLLER_ADAPTER_SCHEMA, "kind": self.kind.value}
        return state_sha256(state)

    def recurrent_state_snapshot(self) -> Tensor | None:
        if self.ppo is None:
            return None
        return self.ppo.recurrent_state

    def restore_recurrent_state(self, state: Tensor | None) -> None:
        if self.ppo is None:
            if state is not None:
                raise ValueError("only PPO has recurrent runtime state")
            return
        self.ppo.restore_recurrent_state(state)


def _cql_transition(step: FactualPPOStep) -> OptionTransition:
    reward_audit = state_sha256(
        {
            "reward": step.reward,
            "duration": step.duration,
            "deployed_action": step.deployed_action.value,
        }
    )
    constraint_audit = state_sha256(step.constraint_costs.to_dict())
    return OptionTransition(
        observation=step.observation,
        action=step.deployed_action,
        reward=step.reward,
        next_observation=step.next_observation,
        terminal=step.terminal,
        duration=step.duration,
        behavior_propensity=math.exp(step.behavior_log_probability),
        legal_actions=step.legal_actions,
        next_legal_actions=step.next_legal_actions,
        reward_audit_sha256=reward_audit,
        constraint_audit_sha256=constraint_audit,
        constraints_feasible=(
            step.constraint_costs.damage <= 0.05
            and step.constraint_costs.compute <= 0.75
            and step.constraint_costs.churn <= 0.25
        ),
    )


@dataclass(frozen=True, slots=True)
class _ProbeCheckpoint:
    family: EcologyFamily
    interface_seed: int
    body_seed: int
    interface_state: Mapping[str, Any]
    body_state: Mapping[str, Any]
    plan: ImplantationPlan


def _enable_fail_closed_determinism() -> dict[str, object]:
    """Enable process-wide deterministic execution before any donor is built."""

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


def run_ecology_lifetimes(
    *,
    seed: int,
    lineage_condition: LineageCondition,
    controller_kind: LifetimeControllerKind,
    data_factory: LifetimeDataFactory,
    config: EcologyLifetimeConfig | None = None,
    interface_factory: EcologyInterfaceFactory = default_interface_factory,
) -> EcologyLifetimeArtifact:
    """Run one six-life Williams row without any validation/test exposure."""

    determinism_audit = _enable_fail_closed_determinism()
    _validate_seed(seed)
    if not isinstance(lineage_condition, LineageCondition):
        raise TypeError("lineage_condition must be a LineageCondition")
    if not isinstance(controller_kind, LifetimeControllerKind):
        raise TypeError("controller_kind must be a LifetimeControllerKind")
    if not isinstance(data_factory, LifetimeDataFactory):
        raise TypeError("data_factory does not implement LifetimeDataFactory")
    resolved = EcologyLifetimeConfig() if config is None else config
    device = torch.device(resolved.device)
    schedule = counterbalanced_schedule(seed % len(EcologyFamily))
    previous_bundle: LineageBundle | None = None
    probes: list[_ProbeCheckpoint] = []
    lives: list[dict[str, object]] = []
    retention_matrix: list[dict[str, object]] = []
    exposure_ledger: list[dict[str, object]] = []

    for life_index, family in enumerate(schedule.family_order):
        seeds = _life_seed_plan(seed, life_index, family)
        train_batches = _load_batches(
            data_factory,
            family,
            EcologyExposure.TRAIN,
            seeds["train_data"],
        )
        development_batches = _load_batches(
            data_factory,
            family,
            EcologyExposure.INTERNAL_DEVELOPMENT,
            seeds["development_data"],
        )
        exposure_ledger.extend(
            (
                _exposure_record(
                    life_index,
                    family,
                    "ACQUISITION",
                    seeds["train_data"],
                    train_batches,
                ),
                _exposure_record(
                    life_index,
                    family,
                    "INTERNAL_EVALUATION",
                    seeds["development_data"],
                    development_batches,
                ),
            )
        )

        genome = _make_genome(seeds["genome_initialization"], device)
        interface = interface_factory(family, seeds["interface_initialization"]).to(device)
        body = _make_body(seeds["body_initialization"], device)
        phenotype = _FreshPhenotypeEnvelope(body, interface)
        interface.assert_disjoint_from(genome.parameters())
        controller_initialization_seed = seeds["controller_initialization"]
        controller = _LifetimeControllerAdapter(
            controller_kind,
            observation_dimension=len(CONTROLLER_OBSERVATION_FEATURES),
            config=resolved,
            initialization_seed=controller_initialization_seed,
            device=device,
        )
        body_optimizer = torch.optim.AdamW(
            tuple(genome.parameters()) + tuple(body.parameters()) + tuple(interface.parameters()),
            lr=resolved.learning_rate,
        )
        optimizers = (body_optimizer, *controller.extra_optimizers)
        memory = EpisodicMemoryState.zeros(train_batches[0].batch_size, like=genome.prototypes)
        regulatory_holder = RegulatoryDNAHolder(RegulatoryDNA.reference(genome.dna.abi))
        targets = FreshLifeTargets(
            genome=genome,
            phenotype=phenotype,
            optimizers=optimizers,
            episodic_memory=memory,
            replay=controller.replay,
            bandit=controller.bandit,
            cql=controller.cql,
            regulatory_dna=regulatory_holder,
            ppo=controller.ppo,
        )
        inherited_components: tuple[str, ...] = ()
        import_receipt_sha256: str | None = None
        if previous_bundle is not None:
            policy = _condition_policy(lineage_condition, controller_kind)
            receipt = import_lineage(previous_bundle, targets, policy)
            inherited_components = receipt.inherited_components
            import_receipt_sha256 = receipt.receipt_sha256
        if any(optimizer.state for optimizer in optimizers):
            raise RuntimeError("an optimizer carried slots into a fresh life")

        genome_before = state_sha256(genome.state_dict())
        controller_before = controller.state_sha256()
        interface_before = state_sha256(interface.state_dict())
        body_before = state_sha256(body.state_dict())
        plan = ImplantationPlan()
        history: list[ImplantationPlan] = []
        initial_evaluation = _frozen_evaluate(
            development_batches,
            genome,
            body,
            interface,
            plan,
            controller,
            regulatory_holder,
            device,
        )

        controller.begin_life()
        generator = torch.Generator(device=device).manual_seed(seeds["controller_sampling"])
        first_loss = _loss_only(train_batches[0], genome, body, interface, plan, None, device)
        ema_loss = first_loss
        controller_observation = _development_observation(
            current_loss=first_loss,
            ema_loss=ema_loss,
            loss_slope=0.0,
            gradient_norm=0.0,
            age_fraction=0.0,
            plan_fraction=0.0,
            resource_fraction=0.0,
            constraint_pressure=0.0,
            device=device,
        )
        factual_steps: list[FactualPPOStep] = []
        action_audit: list[dict[str, object]] = []
        peak_implants = 0
        for update_index in range(resolved.acquisition_steps):
            batch = train_batches[update_index % len(train_batches)]
            primitive = interface.encode(
                batch.observations.to(device),
                None if batch.valid is None else batch.valid.to(device),
            )
            legal = _structural_legal_mask(
                plan,
                history,
                regulatory_holder.current,
                genome,
                primitive,
            )
            plan_fraction = len(plan.skills) / regulatory_holder.current.maximum_implants
            decision = controller.decide(
                controller_observation,
                legal,
                plan_fraction=plan_fraction,
                generator=generator,
            )
            before_plan = plan
            plan = _apply_structural_action(
                decision.option,
                legal,
                plan,
                history,
                regulatory_holder.current,
                genome,
                primitive,
            )
            post_loss, gradient_norm, memory = _train_step(
                batch,
                genome,
                body,
                interface,
                plan,
                memory,
                body_optimizer,
                resolved.maximum_gradient_norm,
                device,
            )
            slope = post_loss - float(
                controller_observation.vector[
                    CONTROLLER_OBSERVATION_FEATURES.index("current_loss")
                ].item()
            )
            ema_loss = 0.8 * ema_loss + 0.2 * post_loss
            changed = before_plan != plan
            costs = ConstraintCosts(
                damage=max(0.0, slope),
                compute=(1.0 + len(plan.skills))
                / (1.0 + regulatory_holder.current.maximum_implants),
                churn=float(changed),
            )
            next_legal = _structural_legal_mask(
                plan,
                history,
                regulatory_holder.current,
                genome,
                primitive,
            )
            next_observation = _development_observation(
                current_loss=post_loss,
                ema_loss=ema_loss,
                loss_slope=slope,
                gradient_norm=gradient_norm,
                age_fraction=0.0,
                plan_fraction=len(plan.skills) / regulatory_holder.current.maximum_implants,
                resource_fraction=costs.compute,
                constraint_pressure=costs.damage + costs.churn,
                device=device,
            )
            factual = FactualPPOStep(
                observation=controller_observation,
                next_observation=next_observation,
                deployed_action=decision.option,
                behavior_log_probability=decision.behavior_log_probability,
                reward=-slope,
                duration=1,
                terminal=update_index == resolved.acquisition_steps - 1,
                legal_actions=legal,
                next_legal_actions=next_legal,
                constraint_costs=costs,
            )
            controller.record(factual)
            factual_steps.append(factual)
            action_audit.append(
                {
                    "update_index": update_index,
                    "deployed_action": decision.option.value,
                    "behavior_propensity": decision.behavior_propensity,
                    "fallback_to_noop": decision.fallback_to_noop,
                    "out_of_support": decision.out_of_support,
                    "legal_actions": [
                        option.value
                        for index, option in enumerate(DEFAULT_OPTIONS)
                        if bool(legal[index])
                    ],
                    "before_plan_sha256": before_plan.sha256(),
                    "after_plan_sha256": plan.sha256(),
                    "reward": factual.reward,
                    "duration": factual.duration,
                    "constraint_costs": costs.to_dict(),
                    "observation_schema_sha256": factual.observation.schema_sha256,
                    "calendar_feature_value": 0.0,
                }
            )
            controller_observation = next_observation
            peak_implants = max(peak_implants, len(plan.skills))

        controller_update = dict(controller.finish_life(seed=seeds["controller_update"]))
        if controller.ppo is not None and controller.ppo.recurrent_state is not None:
            raise RuntimeError("PPO recurrent state leaked across the life boundary")
        final_evaluation = _frozen_evaluate(
            development_batches,
            genome,
            body,
            interface,
            plan,
            controller,
            regulatory_holder,
            device,
        )

        probe = _ProbeCheckpoint(
            family=family,
            interface_seed=seeds["interface_initialization"],
            body_seed=seeds["body_initialization"],
            interface_state=cast(Mapping[str, Any], deep_clone_state(interface.state_dict())),
            body_state=cast(Mapping[str, Any], deep_clone_state(body.state_dict())),
            plan=plan,
        )
        probes.append(probe)
        recovery = _fresh_body_recovery(
            train_batches,
            development_batches,
            family,
            genome,
            plan,
            controller,
            regulatory_holder,
            resolved,
            interface_factory,
            seeds["recovery_interface"],
            seeds["recovery_body"],
            device,
        )
        exposure_ledger.append(
            _exposure_record(
                life_index,
                family,
                "FRESH_BODY_RECOVERY",
                seeds["train_data"],
                train_batches,
            )
        )

        bundle = export_lineage(
            genome,
            source_life_index=life_index,
            parent_payload_sha256=(
                None if previous_bundle is None else previous_bundle.payload_sha256
            ),
            bandit=controller.bandit,
            cql=controller.cql,
            replay=(controller.replay if controller.cql is not None else None),
            regulatory_dna=regulatory_holder,
            ppo=controller.ppo,
        )
        _assert_bundle_excludes_fresh_state(bundle, phenotype)
        previous_bundle = bundle

        retention: dict[str, float | None] = {
            retained_family.value: None for retained_family in EcologyFamily
        }
        retention_audits: dict[str, object] = {}
        for retained_probe in probes:
            retained_seed = _derive_seed(
                seed,
                "development-data",
                schedule.family_order.index(retained_probe.family),
                retained_probe.family.value,
            )
            retained_batches = _load_batches(
                data_factory,
                retained_probe.family,
                EcologyExposure.INTERNAL_DEVELOPMENT,
                retained_seed,
            )
            exposure_ledger.append(
                _exposure_record(
                    life_index,
                    retained_probe.family,
                    "RETENTION",
                    retained_seed,
                    retained_batches,
                )
            )
            retained_interface = interface_factory(
                retained_probe.family, retained_probe.interface_seed
            ).to(device)
            retained_interface.load_state_dict(retained_probe.interface_state, strict=True)
            retained_body = _make_body(retained_probe.body_seed, device)
            retained_body.load_state_dict(retained_probe.body_state, strict=True)
            audit = _frozen_evaluate(
                retained_batches,
                genome,
                retained_body,
                retained_interface,
                retained_probe.plan,
                controller,
                regulatory_holder,
                device,
            )
            retention[retained_probe.family.value] = cast(float, audit["score"])
            retention_audits[retained_probe.family.value] = audit
        retention_matrix.append(
            {
                "after_life": life_index,
                "scores": retention,
                "hash_invariant": all(
                    cast(bool, cast(Mapping[str, object], item)["hash_invariant"])
                    for item in retention_audits.values()
                ),
            }
        )

        genome_after = state_sha256(genome.state_dict())
        controller_after = controller.state_sha256()
        resources = _resource_payload(
            genome,
            body,
            interface,
            body_optimizer,
            controller,
            peak_implants,
            resolved.acquisition_steps,
            sum(batch.batch_size for batch in train_batches),
        )
        lives.append(
            {
                "life_index": life_index,
                "family": family.value,
                "paired_seeds": seeds,
                "controller_construction_seed": controller_initialization_seed,
                "requested_lineage_condition": lineage_condition.value,
                "inherited_components": list(inherited_components),
                "lineage_import_receipt_sha256": import_receipt_sha256,
                "genome_before_sha256": genome_before,
                "genome_after_sha256": genome_after,
                "regulatory_dna_sha256": regulatory_holder.sha256(),
                "structural_dna_sha256": genome.dna.sha256(),
                "skill_abi_sha256": genome.dna.abi.sha256(),
                "controller_before_sha256": controller_before,
                "controller_after_sha256": controller_after,
                "interface_before_sha256": interface_before,
                "interface_after_sha256": state_sha256(interface.state_dict()),
                "interface_manifest": interface.to_dict(),
                "body_before_sha256": body_before,
                "body_after_sha256": state_sha256(body.state_dict()),
                "interface_fresh": True,
                "body_fresh": True,
                "optimizer_fresh": True,
                "episodic_memory_fresh": True,
                "calendar_feature_disabled": True,
                "initial_internal_evaluation": initial_evaluation,
                "final_internal_evaluation": final_evaluation,
                "acquisition_delta": cast(float, final_evaluation["score"])
                - cast(float, initial_evaluation["score"]),
                "final_plan": plan.to_dict(),
                "structural_actions": action_audit,
                "controller_update": controller_update,
                "factual_rollout_sha256": state_sha256(
                    tuple(_factual_step_hash_payload(step) for step in factual_steps)
                ),
                "fresh_body_recovery": recovery,
                "retention_audits": retention_audits,
                "lineage_bundle_sha256": bundle.payload_sha256,
                "lineage_parent_sha256": bundle.parent_payload_sha256,
                "lineage_schema": bundle.schema,
                "ppo_state_in_lineage": bundle.ppo_state is not None,
                "ppo_state_sha256": bundle.ppo_sha256,
                "ppo_optimizer_slots_in_lineage": False,
                "ppo_recurrent_hidden_in_lineage": False,
                "bundle_excludes_adapter_head_body_optimizer_memory": True,
                "resources": resources,
            }
        )

    payload: dict[str, object] = {
        "schema": LIFETIME_RUN_SCHEMA,
        "status": "RETROSPECTIVE_INTERNAL_DEVELOPMENT_ONLY",
        "seed": seed,
        "seed_derivation_schema": SEED_DERIVATION_SCHEMA,
        "schedule": schedule.to_dict(),
        "schedule_sha256": schedule.sha256(),
        "controller_kind": controller_kind.value,
        "controller_support": {kind.value: "IMPLEMENTED" for kind in LifetimeControllerKind},
        "lineage_condition": lineage_condition.value,
        "config": resolved.to_dict(),
        "data_provenance": copy.deepcopy(dict(data_factory.provenance())),
        "allowed_exposures": [exposure.value for exposure in EcologyExposure],
        "exposure_ledger": exposure_ledger,
        "lives": lives,
        "retention_matrix": retention_matrix,
        "validation_exposed": False,
        "sealed_test_exposed": False,
        "confirmatory": False,
        "confirmatory_claims_prohibited": True,
        "allowed_claims": ["DESCRIPTIVE", "HYPOTHESIS_GENERATING"],
        "rl_metric_scope": "INTERNAL_ACTION_PREDICTION_ACCURACY_NOT_ENVIRONMENT_RETURN",
        "calendar_feature_disabled": True,
        "determinism": determinism_audit,
        "lineage_bundle_schema": LINEAGE_SCHEMA,
        "ppo_state_in_lineage": True,
        "ppo_optimizer_slots_in_lineage": False,
        "ppo_recurrent_hidden_in_lineage": False,
    }
    return EcologyLifetimeArtifact.create(payload)


def _load_batches(
    factory: LifetimeDataFactory,
    family: EcologyFamily,
    exposure: EcologyExposure,
    seed: int,
) -> tuple[EcologyLifetimeBatch, ...]:
    batches = factory.batches(family, exposure, seed=seed)
    if not batches:
        raise ValueError("every ecology exposure must contain at least one batch")
    if any(batch.family is not family or batch.exposure is not exposure for batch in batches):
        raise ValueError("data factory returned a mismatched family or exposure")
    schemas = {batch.source_sha256 for batch in batches}
    if len(schemas) != 1:
        raise ValueError("one exposure cannot mix source snapshots")
    return tuple(batch.clone() for batch in batches)


def _make_genome(seed: int, device: torch.device) -> LearnedGenome:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return LearnedGenome().to(device)


def _make_body(seed: int, device: torch.device) -> FreshLifetimeBody:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return FreshLifetimeBody().to(device)


def _condition_inherits_controller(condition: LineageCondition) -> bool:
    return condition in {
        LineageCondition.FULL,
        LineageCondition.CONTROLLER_ONLY,
    }


def _condition_policy(
    condition: LineageCondition,
    controller_kind: LifetimeControllerKind,
) -> InheritancePolicy:
    base = InheritancePolicy.for_condition(condition)
    inherit_controller = _condition_inherits_controller(condition)
    return InheritancePolicy(
        skill_weights=base.skill_weights,
        prototypes=base.prototypes,
        genes=base.genes,
        regulation=base.regulation,
        bandit=(inherit_controller and controller_kind is LifetimeControllerKind.CAUSAL_BANDIT),
        cql=(inherit_controller and controller_kind is LifetimeControllerKind.DISCRETE_CQL),
        replay=(inherit_controller and controller_kind is LifetimeControllerKind.DISCRETE_CQL),
        regulatory_dna=base.regulatory_dna,
        ppo=(inherit_controller and controller_kind is LifetimeControllerKind.MASKED_RECURRENT_PPO),
    )


def _encode(
    batch: EcologyLifetimeBatch,
    interface: FreshEcologyInterface,
    device: torch.device,
) -> PrimitiveBatch:
    return interface.encode(
        batch.observations.to(device),
        None if batch.valid is None else batch.valid.to(device),
    )


def _forward_logits(
    batch: EcologyLifetimeBatch,
    genome: LearnedGenome,
    body: FreshLifetimeBody,
    interface: FreshEcologyInterface,
    plan: ImplantationPlan,
    memory: EpisodicMemoryState | None,
    device: torch.device,
) -> tuple[Tensor, EpisodicMemoryState | None]:
    primitive = _encode(batch, interface, device)
    compatible_memory = memory
    if memory is not None and memory.values.shape[0] != batch.batch_size:
        compatible_memory = EpisodicMemoryState.zeros(batch.batch_size, like=genome.prototypes)
    output = body(primitive, genome, plan, compatible_memory)
    return interface.readout(output.hidden, primitive.valid), output.next_memory


def _loss_only(
    batch: EcologyLifetimeBatch,
    genome: LearnedGenome,
    body: FreshLifetimeBody,
    interface: FreshEcologyInterface,
    plan: ImplantationPlan,
    memory: EpisodicMemoryState | None,
    device: torch.device,
) -> float:
    with torch.no_grad():
        logits, _ = _forward_logits(batch, genome, body, interface, plan, memory, device)
        loss = functional.cross_entropy(logits, batch.targets.to(device))
    value = float(loss.item())
    if not math.isfinite(value):
        raise FloatingPointError("ecology loss is non-finite")
    return value


def _train_step(
    batch: EcologyLifetimeBatch,
    genome: LearnedGenome,
    body: FreshLifetimeBody,
    interface: FreshEcologyInterface,
    plan: ImplantationPlan,
    memory: EpisodicMemoryState,
    optimizer: torch.optim.Optimizer,
    maximum_gradient_norm: float,
    device: torch.device,
) -> tuple[float, float, EpisodicMemoryState]:
    genome.train()
    body.train()
    interface.train()
    optimizer.zero_grad(set_to_none=True)
    logits, next_memory = _forward_logits(batch, genome, body, interface, plan, memory, device)
    loss = functional.cross_entropy(logits, batch.targets.to(device))
    torch.autograd.backward(loss)
    parameters = tuple(
        parameter
        for group in optimizer.param_groups
        for parameter in cast(Sequence[nn.Parameter], group["params"])
    )
    if any(
        parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
        for parameter in parameters
    ):
        raise FloatingPointError("ecology training produced non-finite gradients")
    raw_norm = nn.utils.clip_grad_norm_(parameters, maximum_gradient_norm, error_if_nonfinite=True)
    optimizer.step()
    resolved_memory = (
        EpisodicMemoryState.zeros(batch.batch_size, like=genome.prototypes)
        if next_memory is None
        else next_memory.detached()
    )
    post_loss = _loss_only(batch, genome, body, interface, plan, resolved_memory, device)
    gradient_norm = float(raw_norm.detach().item())
    if not math.isfinite(gradient_norm):
        raise FloatingPointError("ecology gradient norm is non-finite")
    return post_loss, gradient_norm, resolved_memory


def _frozen_evaluate(
    batches: Sequence[EcologyLifetimeBatch],
    genome: LearnedGenome,
    body: FreshLifetimeBody,
    interface: FreshEcologyInterface,
    plan: ImplantationPlan,
    controller: _LifetimeControllerAdapter,
    regulatory_holder: RegulatoryDNAHolder,
    device: torch.device,
) -> dict[str, object]:
    before = _evaluation_participant_sha256(
        genome, body, interface, plan, controller, regulatory_holder
    )
    rng_before = capture_rng_state()
    recurrent_before = controller.recurrent_state_snapshot()
    modes = (genome.training, body.training, interface.training)
    genome.eval()
    body.eval()
    interface.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    try:
        with torch.inference_mode():
            for batch in batches:
                logits, _ = _forward_logits(batch, genome, body, interface, plan, None, device)
                targets = batch.targets.to(device)
                total_loss += float(
                    functional.cross_entropy(logits, targets, reduction="sum").item()
                )
                total_correct += int((logits.argmax(dim=1) == targets).sum().item())
                total_examples += batch.batch_size
    finally:
        genome.train(modes[0])
        body.train(modes[1])
        interface.train(modes[2])
        controller.restore_recurrent_state(recurrent_before)
        restore_rng_state(rng_before)
    after = _evaluation_participant_sha256(
        genome, body, interface, plan, controller, regulatory_holder
    )
    rng_after = capture_rng_state()
    invariant = before == after and state_sha256(rng_before) == state_sha256(rng_after)
    if not invariant:
        restore_rng_state(rng_before)
        raise RuntimeError("internal evaluation mutated frozen policy state")
    if total_examples < 1:
        raise ValueError("internal evaluation requires examples")
    return {
        "exposure": EcologyExposure.INTERNAL_DEVELOPMENT.value,
        "score": total_correct / total_examples,
        "mean_loss": total_loss / total_examples,
        "examples": total_examples,
        "participant_before_sha256": before,
        "participant_after_sha256": after,
        "hash_invariant": True,
        "policy_frozen": True,
        "ephemeral_recurrent_state_restored": True,
        "memory_writes_committed": False,
        "confirmatory": False,
    }


def _evaluation_participant_sha256(
    genome: LearnedGenome,
    body: FreshLifetimeBody,
    interface: FreshEcologyInterface,
    plan: ImplantationPlan,
    controller: _LifetimeControllerAdapter,
    regulatory_holder: RegulatoryDNAHolder,
) -> str:
    recurrent_state = None if controller.ppo is None else controller.ppo.recurrent_state
    return state_sha256(
        {
            "genome": genome.state_dict(),
            "body": body.state_dict(),
            "interface": interface.state_dict(),
            "plan": plan.to_dict(),
            "controller": controller.state_sha256(),
            "controller_recurrent_state": recurrent_state,
            "regulatory_dna": regulatory_holder.state_dict(),
        }
    )


def _fresh_body_recovery(
    train_batches: Sequence[EcologyLifetimeBatch],
    development_batches: Sequence[EcologyLifetimeBatch],
    family: EcologyFamily,
    genome: LearnedGenome,
    plan: ImplantationPlan,
    controller: _LifetimeControllerAdapter,
    regulatory_holder: RegulatoryDNAHolder,
    config: EcologyLifetimeConfig,
    interface_factory: EcologyInterfaceFactory,
    interface_seed: int,
    body_seed: int,
    device: torch.device,
) -> dict[str, object]:
    interface = interface_factory(family, interface_seed).to(device)
    body = _make_body(body_seed, device)
    interface.assert_disjoint_from(genome.parameters())
    optimizer = torch.optim.AdamW(
        tuple(body.parameters()) + tuple(interface.parameters()), lr=config.learning_rate
    )
    if optimizer.state:
        raise RuntimeError("fresh-body recovery optimizer contains inherited slots")
    genome_before = state_sha256(genome.state_dict())
    controller_before = controller.state_sha256()
    regulatory_before = regulatory_holder.sha256()
    requires_grad = tuple(parameter.requires_grad for parameter in genome.parameters())
    for parameter in genome.parameters():
        parameter.requires_grad_(False)
    try:
        initial = _frozen_evaluate(
            development_batches,
            genome,
            body,
            interface,
            plan,
            controller,
            regulatory_holder,
            device,
        )
        memory = EpisodicMemoryState.zeros(train_batches[0].batch_size, like=genome.prototypes)
        for update_index in range(config.recovery_steps):
            batch = train_batches[update_index % len(train_batches)]
            _, _, memory = _train_step(
                batch,
                genome,
                body,
                interface,
                plan,
                memory,
                optimizer,
                config.maximum_gradient_norm,
                device,
            )
        final = _frozen_evaluate(
            development_batches,
            genome,
            body,
            interface,
            plan,
            controller,
            regulatory_holder,
            device,
        )
    finally:
        for parameter, enabled in zip(genome.parameters(), requires_grad, strict=True):
            parameter.requires_grad_(enabled)
    frozen_unchanged = (
        state_sha256(genome.state_dict()) == genome_before
        and controller.state_sha256() == controller_before
        and regulatory_holder.sha256() == regulatory_before
    )
    if not frozen_unchanged:
        raise RuntimeError("fresh-body recovery mutated inherited state")
    return {
        "interface_seed": interface_seed,
        "body_seed": body_seed,
        "optimizer_slots_fresh": True,
        "steps": config.recovery_steps,
        "initial_score": initial["score"],
        "final_score": final["score"],
        "score_delta": cast(float, final["score"]) - cast(float, initial["score"]),
        "genome_controller_regulatory_frozen": True,
        "interface_final_sha256": state_sha256(interface.state_dict()),
        "body_final_sha256": state_sha256(body.state_dict()),
        "confirmatory": False,
    }


def _development_observation(
    *,
    current_loss: float,
    ema_loss: float,
    loss_slope: float,
    gradient_norm: float,
    age_fraction: float,
    plan_fraction: float,
    resource_fraction: float,
    constraint_pressure: float,
    device: torch.device,
) -> DetachedObservation:
    features = {
        "current_loss": current_loss,
        "ema_loss": ema_loss,
        "loss_slope": loss_slope,
        "gradient_norm": gradient_norm,
        "age_fraction": age_fraction,
        "plan_fraction": plan_fraction,
        "resource_fraction": resource_fraction,
        "constraint_pressure": constraint_pressure,
    }
    if tuple(sorted(features)) != CONTROLLER_OBSERVATION_FEATURES:
        raise RuntimeError("controller observation schema drifted")
    if age_fraction != 0.0:
        raise ValueError("calendar/age features are disabled in Williams lifetimes")
    return DetachedObservation.from_mapping(features, device=device)


def _structural_legal_mask(
    plan: ImplantationPlan,
    history: Sequence[ImplantationPlan],
    regulatory_dna: RegulatoryDNA,
    genome: LearnedGenome,
    primitive: PrimitiveBatch,
) -> Tensor:
    regulatory_dna.validate(genome.dna.abi)
    genome.dna.assert_plan(plan.skills, primitive)
    program = regulatory_dna.program(batch_layout(primitive))
    legal = torch.zeros(len(DEFAULT_OPTIONS), dtype=torch.bool)
    legal[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = True
    missing = tuple(skill for skill in program.skills if skill not in plan.skills)
    if missing and len(plan.skills) < regulatory_dna.maximum_implants:
        candidate = ImplantationPlan((*plan.skills, missing[0]))
        genome.dna.assert_plan(candidate.skills, primitive)
        legal[DEFAULT_OPTIONS.index(OptionKind.EXPRESS)] = True
    if plan.skills:
        candidate = ImplantationPlan(plan.skills[:-1])
        genome.dna.assert_plan(candidate.skills, primitive)
        legal[DEFAULT_OPTIONS.index(OptionKind.PRUNE)] = True
    if history:
        genome.dna.assert_plan(history[-1].skills, primitive)
        legal[DEFAULT_OPTIONS.index(OptionKind.ROLLBACK)] = True
    return legal


def _apply_structural_action(
    action: OptionKind,
    legal_actions: Tensor,
    plan: ImplantationPlan,
    history: list[ImplantationPlan],
    regulatory_dna: RegulatoryDNA,
    genome: LearnedGenome,
    primitive: PrimitiveBatch,
) -> ImplantationPlan:
    legal = _legal_mask(legal_actions)
    action_index = DEFAULT_OPTIONS.index(action)
    if not bool(legal[action_index]):
        raise ValueError("controller attempted an ABI-illegal structural action")
    if action is OptionKind.NOOP:
        return plan
    program = regulatory_dna.program(batch_layout(primitive))
    if action is OptionKind.EXPRESS:
        missing = tuple(skill for skill in program.skills if skill not in plan.skills)
        if not missing:
            raise RuntimeError("EXPRESS was legal without a missing DNA skill")
        candidate = ImplantationPlan((*plan.skills, missing[0]))
        genome.dna.assert_plan(candidate.skills, primitive)
        history.append(plan)
        return candidate
    if action is OptionKind.PRUNE:
        candidate = ImplantationPlan(plan.skills[:-1])
        genome.dna.assert_plan(candidate.skills, primitive)
        history.append(plan)
        return candidate
    if action is OptionKind.ROLLBACK:
        candidate = history[-1]
        genome.dna.assert_plan(candidate.skills, primitive)
        history.pop()
        return candidate
    raise ValueError("only NOOP, EXPRESS, PRUNE and ROLLBACK have structural semantics")


def _legal_mask(mask: Tensor) -> Tensor:
    if mask.shape != (len(DEFAULT_OPTIONS),) or mask.dtype is not torch.bool:
        raise ValueError("development legal mask must be boolean over OptionKind")
    if not bool(mask[DEFAULT_OPTIONS.index(OptionKind.NOOP)]):
        raise ValueError("development legal mask must keep NOOP legal")
    return mask.detach().cpu().clone()


def _life_seed_plan(seed: int, life_index: int, family: EcologyFamily) -> dict[str, int]:
    domains = (
        "genome-initialization",
        "interface-initialization",
        "body-initialization",
        "controller-initialization",
        "controller-sampling",
        "controller-update",
        "train-data",
        "development-data",
        "recovery-interface",
        "recovery-body",
    )
    return {
        domain.replace("-", "_"): _derive_seed(seed, domain, life_index, family.value)
        for domain in domains
    }


def _derive_seed(seed: int, domain: str, life_index: int, family: str) -> int:
    _validate_seed(seed)
    if not domain or life_index < 0 or not family:
        raise ValueError("seed derivation domain is invalid")
    payload = json.dumps(
        {
            "schema": SEED_DERIVATION_SCHEMA,
            "seed": seed,
            "domain": domain,
            "life_index": life_index,
            "family": family,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") % (2**63)


def _exposure_record(
    life_index: int,
    family: EcologyFamily,
    purpose: str,
    seed: int,
    batches: Sequence[EcologyLifetimeBatch],
) -> dict[str, object]:
    exposure = batches[0].exposure
    indices = tuple(int(index.item()) for batch in batches for index in batch.sample_indices)
    return {
        "life_index": life_index,
        "family": family.value,
        "purpose": purpose,
        "exposure": exposure.value,
        "paired_seed": seed,
        "batches": len(batches),
        "examples": sum(batch.batch_size for batch in batches),
        "sample_order_sha256": state_sha256(indices),
        "source_sha256": batches[0].source_sha256,
        "validation_exposed": False,
        "sealed_test_exposed": False,
    }


def _resource_payload(
    genome: LearnedGenome,
    body: FreshLifetimeBody,
    interface: FreshEcologyInterface,
    body_optimizer: torch.optim.Optimizer,
    controller: _LifetimeControllerAdapter,
    peak_implants: int,
    updates: int,
    train_examples_available: int,
) -> dict[str, object]:
    controller_parameters = 0
    if controller.cql is not None:
        controller_parameters = sum(parameter.numel() for parameter in controller.cql.parameters())
    elif controller.ppo is not None:
        controller_parameters = sum(parameter.numel() for parameter in controller.ppo.parameters())
    optimizer_tensors = tuple(
        value
        for slot in body_optimizer.state.values()
        for value in slot.values()
        if isinstance(value, Tensor)
    )
    return {
        "genome_parameters": sum(parameter.numel() for parameter in genome.parameters()),
        "fresh_body_parameters": sum(parameter.numel() for parameter in body.parameters()),
        "fresh_interface_parameters": sum(
            parameter.numel() for parameter in interface.parameters()
        ),
        "controller_parameters": controller_parameters,
        "optimizer_slot_tensors": len(optimizer_tensors),
        "optimizer_slot_bytes": sum(
            tensor.numel() * tensor.element_size() for tensor in optimizer_tensors
        ),
        "peak_expressed_skills": peak_implants,
        "acquisition_updates": updates,
        "train_examples_available": train_examples_available,
        "wall_clock_used_for_claims": False,
    }


def _assert_bundle_excludes_fresh_state(
    bundle: LineageBundle, phenotype: _FreshPhenotypeEnvelope
) -> None:
    fresh_names = set(phenotype.state_dict())
    inherited_names = {
        name for component in bundle.genome_components.values() for name in component
    }
    if fresh_names & inherited_names:
        raise RuntimeError("fresh body/interface tensors entered the heritable genome")
    forbidden_top_level = {
        "phenotype",
        "adapter",
        "head",
        "body",
        "optimizer",
        "episodic_memory",
    }
    if forbidden_top_level & set(bundle.state_dict()):
        raise RuntimeError("fresh per-life state entered the lineage bundle")


def _factual_step_hash_payload(step: FactualPPOStep) -> dict[str, object]:
    return {
        "observation": step.observation.vector,
        "observation_schema_sha256": step.observation.schema_sha256,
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


def _validate_seed(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be non-negative")


def _validate_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _json_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _assert_json_primitive(value: object, path: str = "payload") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_primitive(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{path} JSON object keys must be strings")
        for key, item in value.items():
            _assert_json_primitive(item, f"{path}.{key}")
        return
    raise TypeError(f"{path} is not JSON-primitive: {type(value).__name__}")
