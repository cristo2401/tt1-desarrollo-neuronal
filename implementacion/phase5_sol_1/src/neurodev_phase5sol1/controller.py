"""Controladores seguros y desacoplados para Phase 5-SOL.1.

El bandit aprende exclusivamente diferencias causales candidato--NOOP obtenidas
desde el mismo estado. El controlador CQL actua a una escala mas lenta sobre
opciones de desarrollo. Ninguna de las dos APIs acepta identificadores de
dataset, tarea o familia como parte de su observacion.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol, cast

import torch
from torch import Tensor, nn
from torch.nn import functional

NOOP_ACTION_ID: Final = "NOOP"
_FORBIDDEN_FEATURE_FRAGMENTS: Final = (
    "dataset_id",
    "dataset_name",
    "task_id",
    "task_name",
    "family_id",
    "family_name",
    "sample_id",
    "source_name",
    "target_label",
    "class_label",
)


class OptionKind(StrEnum):
    """Opciones temporales del ciclo de vida, siempre incluyendo NOOP."""

    NOOP = "NOOP"
    DORMANT = "DORMANT"
    REUSE = "REUSE"
    EXPRESS = "EXPRESS"
    MATURE = "MATURE"
    PROTECT = "PROTECT"
    PRUNE = "PRUNE"
    ROLLBACK = "ROLLBACK"


DEFAULT_OPTIONS: Final[tuple[OptionKind, ...]] = tuple(OptionKind)


class StatefulController(Protocol):
    """Contrato minimo para checkpoint/transacciones sin importar el nucleo."""

    def state_dict(self) -> Mapping[str, Any]: ...

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> Any: ...


def _feature_name_is_safe(name: str) -> bool:
    lowered = name.casefold()
    return bool(name) and not any(fragment in lowered for fragment in _FORBIDDEN_FEATURE_FRAGMENTS)


def _schema_hash(names: Sequence[str]) -> str:
    encoded = json.dumps(list(names), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class DetachedObservation:
    """Vector numerico detached cuyo schema prohibe identificadores semanticos."""

    vector: Tensor
    feature_names: tuple[str, ...]
    schema_sha256: str = ""

    def __post_init__(self) -> None:
        if self.vector.ndim != 1 or not self.vector.is_floating_point():
            raise ValueError("observation vector must be a floating rank-one tensor")
        if self.vector.numel() < 1 or not bool(torch.isfinite(self.vector).all()):
            raise ValueError("observation vector must be non-empty and finite")
        if len(self.feature_names) != self.vector.numel():
            raise ValueError("feature_names must match observation dimension")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("observation feature names must be unique")
        unsafe = [name for name in self.feature_names if not _feature_name_is_safe(name)]
        if unsafe:
            raise ValueError(f"semantic identifiers are forbidden in observations: {unsafe}")
        expected_hash = _schema_hash(self.feature_names)
        if self.schema_sha256 and self.schema_sha256 != expected_hash:
            raise ValueError("observation schema hash does not match feature names")
        object.__setattr__(self, "vector", self.vector.detach().clone())
        object.__setattr__(self, "schema_sha256", expected_hash)

    @classmethod
    def from_mapping(
        cls,
        features: Mapping[str, float | int | Tensor],
        *,
        device: torch.device | str | None = None,
    ) -> DetachedObservation:
        """Construye una observacion con orden canonico y sin valores textuales."""

        if not features:
            raise ValueError("at least one observation feature is required")
        names = tuple(sorted(features))
        values: list[float] = []
        for name in names:
            if not _feature_name_is_safe(name):
                raise ValueError(f"forbidden observation feature: {name}")
            raw = features[name]
            if isinstance(raw, Tensor):
                if raw.numel() != 1:
                    raise ValueError(f"feature {name} must be scalar")
                value = float(raw.detach().cpu().item())
            elif isinstance(raw, (float, int)) and not isinstance(raw, bool):
                value = float(raw)
            else:
                raise TypeError(f"feature {name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"feature {name} must be finite")
            values.append(value)
        vector = torch.tensor(values, dtype=torch.float32, device=device)
        return cls(vector=vector, feature_names=names)


@dataclass(frozen=True, slots=True)
class CandidateAction:
    """Accion concreta ya filtrada por el compilador tipado."""

    action_id: str
    option: OptionKind
    features: Tensor
    legal: bool = True

    def __post_init__(self) -> None:
        if not self.action_id:
            raise ValueError("action_id cannot be empty")
        if self.features.ndim != 1 or not self.features.is_floating_point():
            raise ValueError("action features must be a floating rank-one tensor")
        if self.features.numel() < 1 or not bool(torch.isfinite(self.features).all()):
            raise ValueError("action features must be non-empty and finite")
        if self.option is OptionKind.NOOP and self.action_id != NOOP_ACTION_ID:
            raise ValueError("the NOOP option must use the canonical NOOP action id")
        if self.action_id == NOOP_ACTION_ID and self.option is not OptionKind.NOOP:
            raise ValueError("the canonical NOOP id is reserved for the NOOP option")
        object.__setattr__(self, "features", self.features.detach().clone())


@dataclass(frozen=True, slots=True)
class ActionEstimate:
    action_id: str
    mean: float
    uncertainty: float
    lower_confidence_bound: float


@dataclass(frozen=True, slots=True)
class BanditDecision:
    action_id: str
    propensity: float
    fallback_to_noop: bool
    exploratory: bool
    estimates: tuple[ActionEstimate, ...]
    policy_probabilities: dict[str, float]


@dataclass(frozen=True, slots=True)
class PairedBanditOutcome:
    """Retorno de un twin causal; el target es candidate_return-noop_return."""

    observation: DetachedObservation
    candidate: CandidateAction
    candidate_return: float
    noop_return: float
    behavior_propensity: float
    pair_hash: str

    def __post_init__(self) -> None:
        if self.candidate.option is OptionKind.NOOP:
            raise ValueError("paired outcomes require a non-NOOP candidate")
        if not math.isfinite(self.candidate_return) or not math.isfinite(self.noop_return):
            raise ValueError("paired returns must be finite")
        if not 0.0 < self.behavior_propensity <= 1.0:
            raise ValueError("behavior propensity must lie in (0, 1]")
        if len(self.pair_hash) != 64 or any(
            character not in "0123456789abcdef" for character in self.pair_hash
        ):
            raise ValueError("pair_hash must be a lowercase SHA-256 digest")

    @property
    def causal_delta(self) -> float:
        return self.candidate_return - self.noop_return


@dataclass(frozen=True, slots=True)
class BanditUpdateAudit:
    pair_hash: str
    action_id: str
    causal_delta: float
    behavior_propensity: float
    importance_weight: float


class CausalContextualBandit:
    """Bayesian linear bandit over interacciones contexto--accion.

    Updates only accept paired candidate-vs-NOOP outcomes. During a sandbox
    trial, an uncertainty-aware softmax supplies exact behavior propensities.
    Deployment requires a positive lower confidence bound or returns NOOP.
    """

    def __init__(
        self,
        observation_dimension: int,
        action_dimension: int,
        *,
        ridge: float = 1.0,
        uncertainty_scale: float = 1.96,
        exploration_scale: float = 1.0,
        temperature: float = 0.25,
        minimum_advantage: float = 0.0,
        propensity_floor: float = 1e-3,
        max_importance_weight: float = 20.0,
        device: torch.device | str = "cpu",
    ) -> None:
        if observation_dimension < 1 or action_dimension < 1:
            raise ValueError("bandit dimensions must be positive")
        positive = {
            "ridge": ridge,
            "uncertainty_scale": uncertainty_scale,
            "temperature": temperature,
            "propensity_floor": propensity_floor,
            "max_importance_weight": max_importance_weight,
        }
        if any(not math.isfinite(value) or value <= 0.0 for value in positive.values()):
            raise ValueError("bandit scale parameters must be finite and positive")
        if exploration_scale < 0.0 or not math.isfinite(exploration_scale):
            raise ValueError("exploration_scale must be finite and non-negative")
        if not math.isfinite(minimum_advantage):
            raise ValueError("minimum_advantage must be finite")
        if propensity_floor > 1.0:
            raise ValueError("propensity_floor cannot exceed one")
        self.observation_dimension = observation_dimension
        self.action_dimension = action_dimension
        self.design_dimension = (
            1 + observation_dimension + action_dimension + observation_dimension * action_dimension
        )
        self.ridge = ridge
        self.uncertainty_scale = uncertainty_scale
        self.exploration_scale = exploration_scale
        self.temperature = temperature
        self.minimum_advantage = minimum_advantage
        self.propensity_floor = propensity_floor
        self.max_importance_weight = max_importance_weight
        self.device = torch.device(device)
        self.precision = (
            torch.eye(self.design_dimension, dtype=torch.float64, device=self.device) * ridge
        )
        self.response = torch.zeros(self.design_dimension, dtype=torch.float64, device=self.device)
        self.update_count = 0
        self.audit: list[BanditUpdateAudit] = []

    def _design(self, observation: DetachedObservation, action: CandidateAction) -> Tensor:
        if observation.vector.numel() != self.observation_dimension:
            raise ValueError("observation dimension does not match bandit")
        if action.features.numel() != self.action_dimension:
            raise ValueError("action feature dimension does not match bandit")
        context = observation.vector.to(device=self.device, dtype=torch.float64)
        action_features = action.features.to(device=self.device, dtype=torch.float64)
        interaction = torch.outer(context, action_features).reshape(-1)
        return torch.cat(
            (
                torch.ones(1, dtype=torch.float64, device=self.device),
                context,
                action_features,
                interaction,
            )
        )

    def estimate(self, observation: DetachedObservation, action: CandidateAction) -> ActionEstimate:
        if action.option is OptionKind.NOOP:
            return ActionEstimate(NOOP_ACTION_ID, 0.0, 0.0, 0.0)
        design = self._design(observation, action)
        posterior_mean = torch.linalg.solve(self.precision, self.response)
        solved = torch.linalg.solve(self.precision, design)
        mean = float(torch.dot(design, posterior_mean).item())
        uncertainty = math.sqrt(max(float(torch.dot(design, solved).item()), 0.0))
        lower = mean - self.uncertainty_scale * uncertainty
        return ActionEstimate(action.action_id, mean, uncertainty, lower)

    @staticmethod
    def _validate_candidates(candidates: Sequence[CandidateAction]) -> None:
        ids = [candidate.action_id for candidate in candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate action ids must be unique")
        legal_noops = [
            candidate
            for candidate in candidates
            if candidate.legal and candidate.option is OptionKind.NOOP
        ]
        if len(legal_noops) != 1:
            raise ValueError("candidate set must contain exactly one legal NOOP")

    def select(
        self,
        observation: DetachedObservation,
        candidates: Sequence[CandidateAction],
        *,
        exploratory: bool = False,
        generator: torch.Generator | None = None,
    ) -> BanditDecision:
        self._validate_candidates(candidates)
        legal = [candidate for candidate in candidates if candidate.legal]
        estimates = tuple(self.estimate(observation, candidate) for candidate in legal)
        by_id = {estimate.action_id: estimate for estimate in estimates}

        if not exploratory:
            non_noop = [estimate for estimate in estimates if estimate.action_id != NOOP_ACTION_ID]
            best = max(non_noop, key=lambda estimate: estimate.mean, default=None)
            if best is None or best.lower_confidence_bound <= self.minimum_advantage:
                return BanditDecision(
                    action_id=NOOP_ACTION_ID,
                    propensity=1.0,
                    fallback_to_noop=True,
                    exploratory=False,
                    estimates=estimates,
                    policy_probabilities={NOOP_ACTION_ID: 1.0},
                )
            return BanditDecision(
                action_id=best.action_id,
                propensity=1.0,
                fallback_to_noop=False,
                exploratory=False,
                estimates=estimates,
                policy_probabilities={best.action_id: 1.0},
            )

        logits = (
            torch.tensor(
                [
                    by_id[candidate.action_id].mean
                    + self.exploration_scale * by_id[candidate.action_id].uncertainty
                    for candidate in legal
                ],
                dtype=torch.float64,
                device=self.device,
            )
            / self.temperature
        )
        probabilities = torch.softmax(logits, dim=0)
        selected_index = int(torch.multinomial(probabilities, 1, generator=generator).item())
        selected = legal[selected_index]
        policy_probabilities = {
            candidate.action_id: float(probabilities[index].item())
            for index, candidate in enumerate(legal)
        }
        return BanditDecision(
            action_id=selected.action_id,
            propensity=policy_probabilities[selected.action_id],
            fallback_to_noop=selected.option is OptionKind.NOOP,
            exploratory=True,
            estimates=estimates,
            policy_probabilities=policy_probabilities,
        )

    def update(self, outcome: PairedBanditOutcome) -> BanditUpdateAudit:
        design = self._design(outcome.observation, outcome.candidate)
        propensity = max(outcome.behavior_propensity, self.propensity_floor)
        importance = min(1.0 / propensity, self.max_importance_weight)
        self.precision.add_(importance * torch.outer(design, design))
        self.response.add_(importance * outcome.causal_delta * design)
        self.update_count += 1
        audit = BanditUpdateAudit(
            pair_hash=outcome.pair_hash,
            action_id=outcome.candidate.action_id,
            causal_delta=outcome.causal_delta,
            behavior_propensity=outcome.behavior_propensity,
            importance_weight=importance,
        )
        self.audit.append(audit)
        return audit

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": "phase5-sol.1-causal-bandit-v1",
            "observation_dimension": self.observation_dimension,
            "action_dimension": self.action_dimension,
            "ridge": self.ridge,
            "uncertainty_scale": self.uncertainty_scale,
            "exploration_scale": self.exploration_scale,
            "temperature": self.temperature,
            "minimum_advantage": self.minimum_advantage,
            "propensity_floor": self.propensity_floor,
            "max_importance_weight": self.max_importance_weight,
            "precision": self.precision.detach().clone(),
            "response": self.response.detach().clone(),
            "update_count": self.update_count,
            "audit": [
                {
                    "pair_hash": item.pair_hash,
                    "action_id": item.action_id,
                    "causal_delta": item.causal_delta,
                    "behavior_propensity": item.behavior_propensity,
                    "importance_weight": item.importance_weight,
                }
                for item in self.audit
            ],
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        if state_dict.get("schema") != "phase5-sol.1-causal-bandit-v1":
            raise ValueError("unsupported causal bandit state")
        if int(state_dict["observation_dimension"]) != self.observation_dimension:
            raise ValueError("causal bandit observation dimension mismatch")
        if int(state_dict["action_dimension"]) != self.action_dimension:
            raise ValueError("causal bandit action dimension mismatch")
        expected_scalars = {
            "ridge": self.ridge,
            "uncertainty_scale": self.uncertainty_scale,
            "exploration_scale": self.exploration_scale,
            "temperature": self.temperature,
            "minimum_advantage": self.minimum_advantage,
            "propensity_floor": self.propensity_floor,
            "max_importance_weight": self.max_importance_weight,
        }
        for name, expected in expected_scalars.items():
            if float(state_dict[name]) != expected:
                raise ValueError(f"causal bandit hyperparameter mismatch: {name}")
        precision = cast(Tensor, state_dict["precision"])
        response = cast(Tensor, state_dict["response"])
        if precision.shape != self.precision.shape or response.shape != self.response.shape:
            raise ValueError("causal bandit posterior shape mismatch")
        self.precision.copy_(precision.to(self.precision))
        self.response.copy_(response.to(self.response))
        self.update_count = int(state_dict["update_count"])
        raw_audit = cast(Sequence[Mapping[str, Any]], state_dict.get("audit", ()))
        self.audit = [
            BanditUpdateAudit(
                pair_hash=str(item["pair_hash"]),
                action_id=str(item["action_id"]),
                causal_delta=float(item["causal_delta"]),
                behavior_propensity=float(item["behavior_propensity"]),
                importance_weight=float(item["importance_weight"]),
            )
            for item in raw_audit
        ]


@dataclass(frozen=True, slots=True)
class OptionTransition:
    observation: DetachedObservation
    action: OptionKind
    reward: float
    next_observation: DetachedObservation
    terminal: bool
    duration: int
    behavior_propensity: float
    legal_actions: Tensor
    next_legal_actions: Tensor
    reward_audit_sha256: str
    constraint_audit_sha256: str
    constraints_feasible: bool

    def __post_init__(self) -> None:
        if self.observation.vector.shape != self.next_observation.vector.shape:
            raise ValueError("current and next CQL observations must match")
        if self.observation.schema_sha256 != self.next_observation.schema_sha256:
            raise ValueError("current and next observations must use the same safe schema")
        expected_shape = (len(DEFAULT_OPTIONS),)
        if (
            self.legal_actions.shape != expected_shape
            or self.next_legal_actions.shape != expected_shape
        ):
            raise ValueError("CQL legal masks have an invalid shape")
        if (
            self.legal_actions.dtype is not torch.bool
            or self.next_legal_actions.dtype is not torch.bool
        ):
            raise TypeError("CQL legal masks must use torch.bool")
        noop_index = DEFAULT_OPTIONS.index(OptionKind.NOOP)
        if not bool(self.legal_actions[noop_index]) or not bool(
            self.next_legal_actions[noop_index]
        ):
            raise ValueError("NOOP must remain legal in every CQL state")
        if not bool(self.legal_actions[DEFAULT_OPTIONS.index(self.action)]):
            raise ValueError("behavior action must be legal")
        if self.duration < 1:
            raise ValueError("option duration must be positive")
        if not math.isfinite(self.reward):
            raise ValueError("CQL reward must be finite")
        if not 0.0 < self.behavior_propensity <= 1.0:
            raise ValueError("CQL behavior propensity must lie in (0, 1]")
        for name, digest in (
            ("reward_audit_sha256", self.reward_audit_sha256),
            ("constraint_audit_sha256", self.constraint_audit_sha256),
        ):
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        object.__setattr__(self, "legal_actions", self.legal_actions.detach().clone())
        object.__setattr__(self, "next_legal_actions", self.next_legal_actions.detach().clone())


@dataclass(frozen=True, slots=True)
class CQLDecision:
    option: OptionKind
    fallback_to_noop: bool
    advantage_lower_confidence_bound: float
    out_of_support: bool
    selected_action_support: int
    mean_q: dict[str, float]
    uncertainty_q: dict[str, float]


@dataclass(frozen=True, slots=True)
class CQLUpdateStats:
    loss: float
    temporal_difference_loss: float
    conservative_penalty: float
    mean_importance_weight: float


class _QNetwork(nn.Module):
    def __init__(self, observation_dimension: int, hidden_dimension: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dimension, hidden_dimension),
            nn.LayerNorm(hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, len(DEFAULT_OPTIONS)),
        )

    def forward(self, observation: Tensor) -> Tensor:
        return cast(Tensor, self.network(observation))


class DiscreteCQLController(nn.Module):
    """Ensemble CQL para opciones demoradas con fallback LCB a NOOP."""

    action_support: Tensor
    observation_support: Tensor
    observation_min: Tensor
    observation_max: Tensor

    def __init__(
        self,
        observation_dimension: int,
        *,
        hidden_dimension: int = 64,
        ensemble_size: int = 3,
        discount: float = 0.99,
        cql_alpha: float = 1.0,
        lcb_scale: float = 1.96,
        minimum_advantage: float = 0.0,
        propensity_floor: float = 1e-3,
        max_importance_weight: float = 20.0,
        target_tau: float = 0.02,
        minimum_action_support: int = 2,
        minimum_observation_support: int = 8,
        ood_tolerance: float = 0.1,
    ) -> None:
        super().__init__()
        if observation_dimension < 1 or hidden_dimension < 1 or ensemble_size < 2:
            raise ValueError("invalid CQL architecture dimensions")
        if not 0.0 < discount <= 1.0 or not 0.0 < target_tau <= 1.0:
            raise ValueError("discount and target_tau must lie in (0, 1]")
        if cql_alpha < 0.0 or lcb_scale <= 0.0:
            raise ValueError("CQL regularization scales are invalid")
        if propensity_floor <= 0.0 or propensity_floor > 1.0:
            raise ValueError("propensity_floor must lie in (0, 1]")
        if max_importance_weight <= 0.0:
            raise ValueError("max_importance_weight must be positive")
        if minimum_action_support < 1 or minimum_observation_support < 1:
            raise ValueError("CQL support thresholds must be positive")
        if ood_tolerance < 0.0 or not math.isfinite(ood_tolerance):
            raise ValueError("ood_tolerance must be finite and non-negative")
        self.observation_dimension = observation_dimension
        self.hidden_dimension = hidden_dimension
        self.ensemble_size = ensemble_size
        self.discount = discount
        self.cql_alpha = cql_alpha
        self.lcb_scale = lcb_scale
        self.minimum_advantage = minimum_advantage
        self.propensity_floor = propensity_floor
        self.max_importance_weight = max_importance_weight
        self.target_tau = target_tau
        self.minimum_action_support = minimum_action_support
        self.minimum_observation_support = minimum_observation_support
        self.ood_tolerance = ood_tolerance
        self.q_heads = nn.ModuleList(
            [_QNetwork(observation_dimension, hidden_dimension) for _ in range(ensemble_size)]
        )
        self.target_heads = copy.deepcopy(self.q_heads)
        for parameter in self.target_heads.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("action_support", torch.zeros(len(DEFAULT_OPTIONS), dtype=torch.long))
        self.register_buffer("observation_support", torch.zeros((), dtype=torch.long))
        self.register_buffer(
            "observation_min",
            torch.full((observation_dimension,), torch.inf, dtype=torch.float32),
        )
        self.register_buffer(
            "observation_max",
            torch.full((observation_dimension,), -torch.inf, dtype=torch.float32),
        )

    def get_extra_state(self) -> dict[str, Any]:
        """Hace que los hiperparametros cientificos formen parte del state_dict."""

        return {
            "schema": "phase5-sol.1-discrete-cql-extra-v1",
            "observation_dimension": self.observation_dimension,
            "hidden_dimension": self.hidden_dimension,
            "ensemble_size": self.ensemble_size,
            "options": [option.value for option in DEFAULT_OPTIONS],
            "discount": self.discount,
            "cql_alpha": self.cql_alpha,
            "lcb_scale": self.lcb_scale,
            "minimum_advantage": self.minimum_advantage,
            "propensity_floor": self.propensity_floor,
            "max_importance_weight": self.max_importance_weight,
            "target_tau": self.target_tau,
            "minimum_action_support": self.minimum_action_support,
            "minimum_observation_support": self.minimum_observation_support,
            "ood_tolerance": self.ood_tolerance,
        }

    def set_extra_state(self, state: Any) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("invalid discrete CQL extra state")
        expected = self.get_extra_state()
        if dict(state) != expected:
            raise ValueError("discrete CQL architecture or hyperparameters mismatch")

    def _ensemble_q(self, observation: Tensor, *, target: bool = False) -> Tensor:
        heads = self.target_heads if target else self.q_heads
        return torch.stack([head(observation) for head in heads], dim=0)

    def select(self, observation: DetachedObservation, legal_actions: Tensor) -> CQLDecision:
        if observation.vector.numel() != self.observation_dimension:
            raise ValueError("CQL observation dimension mismatch")
        if legal_actions.shape != (len(DEFAULT_OPTIONS),) or legal_actions.dtype is not torch.bool:
            raise ValueError("CQL legal action mask is invalid")
        noop_index = DEFAULT_OPTIONS.index(OptionKind.NOOP)
        if not bool(legal_actions[noop_index]):
            raise ValueError("NOOP must be legal")
        device = next(self.parameters()).device
        values = self._ensemble_q(
            observation.vector.to(device=device, dtype=torch.float32).unsqueeze(0)
        )[:, 0, :]
        mean = values.mean(dim=0)
        uncertainty = values.std(dim=0, unbiased=False)
        support_count = int(self.observation_support.item())
        vector = observation.vector.to(device=device, dtype=torch.float32)
        if support_count < self.minimum_observation_support:
            out_of_support = True
        else:
            observed_range = (self.observation_max - self.observation_min).clamp_min(1e-6)
            tolerance = self.ood_tolerance * observed_range + 1e-6
            out_of_support = bool(
                (
                    (vector < self.observation_min - tolerance)
                    | (vector > self.observation_max + tolerance)
                )
                .any()
                .item()
            )
        masked_mean = mean.masked_fill(~legal_actions.to(device), -torch.inf)
        non_noop_mask = legal_actions.to(device).clone()
        non_noop_mask[noop_index] = False
        selected_support = 0
        if not bool(non_noop_mask.any()):
            selected_index = noop_index
            advantage_lcb = -math.inf
        else:
            selected_index = int(
                masked_mean.masked_fill(~non_noop_mask, -torch.inf).argmax().item()
            )
            advantage_mean = mean[selected_index] - mean[noop_index]
            advantage_uncertainty = torch.sqrt(
                uncertainty[selected_index].square() + uncertainty[noop_index].square()
            )
            advantage_lcb = float((advantage_mean - self.lcb_scale * advantage_uncertainty).item())
            selected_support = int(self.action_support[selected_index].item())
            if (
                out_of_support
                or selected_support < self.minimum_action_support
                or advantage_lcb <= self.minimum_advantage
            ):
                selected_index = noop_index
        mean_payload = {
            option.value: float(mean[index].item())
            for index, option in enumerate(DEFAULT_OPTIONS)
            if bool(legal_actions[index])
        }
        uncertainty_payload = {
            option.value: float(uncertainty[index].item())
            for index, option in enumerate(DEFAULT_OPTIONS)
            if bool(legal_actions[index])
        }
        return CQLDecision(
            option=DEFAULT_OPTIONS[selected_index],
            fallback_to_noop=selected_index == noop_index,
            advantage_lower_confidence_bound=advantage_lcb,
            out_of_support=out_of_support,
            selected_action_support=selected_support,
            mean_q=mean_payload,
            uncertainty_q=uncertainty_payload,
        )

    def _loss(
        self, transitions: Sequence[OptionTransition]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if not transitions:
            raise ValueError("CQL update requires at least one transition")
        if any(
            item.observation.vector.numel() != self.observation_dimension for item in transitions
        ):
            raise ValueError("CQL transition observation dimension mismatch")
        device = next(self.parameters()).device
        observations = torch.stack([item.observation.vector for item in transitions]).to(
            device=device, dtype=torch.float32
        )
        next_observations = torch.stack([item.next_observation.vector for item in transitions]).to(
            device=device, dtype=torch.float32
        )
        actions = torch.tensor(
            [DEFAULT_OPTIONS.index(item.action) for item in transitions],
            dtype=torch.long,
            device=device,
        )
        rewards = torch.tensor(
            [item.reward for item in transitions], dtype=torch.float32, device=device
        )
        terminal = torch.tensor(
            [item.terminal for item in transitions], dtype=torch.float32, device=device
        )
        durations = torch.tensor(
            [item.duration for item in transitions], dtype=torch.float32, device=device
        )
        legal = torch.stack([item.legal_actions for item in transitions]).to(device)
        next_legal = torch.stack([item.next_legal_actions for item in transitions]).to(device)
        propensities = torch.tensor(
            [max(item.behavior_propensity, self.propensity_floor) for item in transitions],
            dtype=torch.float32,
            device=device,
        )
        importance = torch.clamp(1.0 / propensities, max=self.max_importance_weight)
        importance = importance / importance.mean().clamp_min(1e-8)

        td_losses: list[Tensor] = []
        penalties: list[Tensor] = []
        discount = torch.pow(torch.full_like(durations, self.discount), durations)
        for online, target in zip(self.q_heads, self.target_heads, strict=True):
            q_values = online(observations)
            behavior_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                online_next = online(next_observations).masked_fill(~next_legal, -torch.inf)
                next_actions = online_next.argmax(dim=1)
                target_next = (
                    target(next_observations).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                )
                bellman_target = rewards + (1.0 - terminal) * discount * target_next
            per_item_td = functional.smooth_l1_loss(behavior_q, bellman_target, reduction="none")
            td_losses.append((importance * per_item_td).mean())
            legal_q = q_values.masked_fill(~legal, -torch.inf)
            penalties.append((torch.logsumexp(legal_q, dim=1) - behavior_q).mean())
        temporal_difference = torch.stack(td_losses).mean()
        conservative_penalty = torch.stack(penalties).mean()
        total = temporal_difference + self.cql_alpha * conservative_penalty
        return total, temporal_difference, conservative_penalty, importance.mean()

    def update_batch(
        self,
        transitions: Sequence[OptionTransition],
        optimizer: torch.optim.Optimizer,
        *,
        max_gradient_norm: float = 5.0,
    ) -> CQLUpdateStats:
        if max_gradient_norm <= 0.0:
            raise ValueError("max_gradient_norm must be positive")
        optimizer.zero_grad(set_to_none=True)
        total, temporal_difference, conservative_penalty, importance = self._loss(transitions)
        torch.autograd.backward(total)
        nn.utils.clip_grad_norm_(self.q_heads.parameters(), max_gradient_norm)
        optimizer.step()
        with torch.no_grad():
            observations = torch.stack([item.observation.vector for item in transitions]).to(
                self.observation_min
            )
            self.observation_min.copy_(
                torch.minimum(self.observation_min, observations.amin(dim=0))
            )
            self.observation_max.copy_(
                torch.maximum(self.observation_max, observations.amax(dim=0))
            )
            self.observation_support.add_(len(transitions))
            for transition in transitions:
                self.action_support[DEFAULT_OPTIONS.index(transition.action)].add_(1)
        self.update_targets()
        return CQLUpdateStats(
            loss=float(total.detach().item()),
            temporal_difference_loss=float(temporal_difference.detach().item()),
            conservative_penalty=float(conservative_penalty.detach().item()),
            mean_importance_weight=float(importance.detach().item()),
        )

    @torch.no_grad()
    def update_targets(self) -> None:
        for online_parameter, target_parameter in zip(
            self.q_heads.parameters(), self.target_heads.parameters(), strict=True
        ):
            target_parameter.lerp_(online_parameter, self.target_tau)
