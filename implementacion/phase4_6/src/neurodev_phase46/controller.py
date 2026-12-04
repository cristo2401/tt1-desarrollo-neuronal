"""Controlador estructural aprendido, auditable y limitado por acciones validas.

El aprendizaje de esta fase es deliberadamente pequeno: una regresion ridge
independiente por accion.  Las comprobaciones transaccionales siguen viviendo en
el motor estructural; este modulo solo estima utilidad y nunca inventa una accion
fuera del conjunto que el motor declara valido.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

type NDArrayFloat = NDArray[np.float64]


class StructuralAction(StrEnum):
    """Acciones que puede proponer el controlador de Phase 4.6."""

    NOOP = "NOOP"
    WIDEN = "WIDEN"
    ADD_BLOCK = "ADD_BLOCK"
    PRUNE = "PRUNE"


FEATURE_NAMES: tuple[str, ...] = (
    "plateau",
    "forgetting",
    "interference",
    "novelty",
    "age_fraction",
    "parameter_pressure",
    "compute_pressure",
    "redundancy",
    "recent_growth",
    "acquisition_slope",
    "retention_slope",
)
"""Orden canonico de las senales disponibles para la politica."""


def context_vector(
    features: Mapping[str, float], feature_names: Sequence[str] = FEATURE_NAMES
) -> tuple[float, ...]:
    """Construye un vector canonico y rechaza senales faltantes/no finitas."""

    missing = [name for name in feature_names if name not in features]
    if missing:
        raise ValueError(f"missing controller features: {', '.join(missing)}")
    values = tuple(float(features[name]) for name in feature_names)
    _validate_context(values, len(feature_names))
    return values


@dataclass(frozen=True, slots=True)
class RewardRecord:
    """Descomposicion auditable de la recompensa estructural diferida."""

    opportunity_delta: float
    retention_delta: float
    adaptation_delta: float
    cost_penalty: float
    damage_penalty: float
    retention_weight: float = 0.35
    adaptation_weight: float = 0.20
    cost_weight: float = 1.0
    damage_weight: float = 1.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in self._values()):
            raise ValueError("reward components and weights must be finite")
        if min(
            self.retention_weight,
            self.adaptation_weight,
            self.cost_weight,
            self.damage_weight,
        ) < 0.0:
            raise ValueError("reward weights must be non-negative")

    @property
    def total(self) -> float:
        """Recompensa: oportunidad + memoria + adaptacion - coste - dano."""

        return float(
            self.opportunity_delta
            + self.retention_weight * self.retention_delta
            + self.adaptation_weight * self.adaptation_delta
            - self.cost_weight * self.cost_penalty
            - self.damage_weight * self.damage_penalty
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "opportunity_delta": self.opportunity_delta,
            "retention_delta": self.retention_delta,
            "adaptation_delta": self.adaptation_delta,
            "cost_penalty": self.cost_penalty,
            "damage_penalty": self.damage_penalty,
            "retention_weight": self.retention_weight,
            "adaptation_weight": self.adaptation_weight,
            "cost_weight": self.cost_weight,
            "damage_weight": self.damage_weight,
            "total": self.total,
        }

    def _values(self) -> tuple[float, ...]:
        return (
            self.opportunity_delta,
            self.retention_delta,
            self.adaptation_delta,
            self.cost_penalty,
            self.damage_penalty,
            self.retention_weight,
            self.adaptation_weight,
            self.cost_weight,
            self.damage_weight,
        )


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    """Observacion minima usada para ajustar el valor de una accion."""

    context: tuple[float, ...]
    action: StructuralAction
    reward: float
    reward_terms: RewardRecord | None = None
    propensity: float | None = None

    def __post_init__(self) -> None:
        if not self.context or not all(math.isfinite(value) for value in self.context):
            raise ValueError("transition context must be non-empty and finite")
        if not math.isfinite(self.reward):
            raise ValueError("transition reward must be finite")
        if self.reward_terms is not None and not math.isclose(
            self.reward, self.reward_terms.total, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("reward must equal reward_terms.total")
        if self.propensity is not None and (
            not math.isfinite(self.propensity) or not 0.0 < self.propensity <= 1.0
        ):
            raise ValueError("propensity must be in (0, 1]")

    @classmethod
    def from_reward_record(
        cls,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: RewardRecord,
        propensity: float | None = None,
    ) -> TransitionRecord:
        return cls(
            context=context,
            action=action,
            reward=reward.total,
            reward_terms=reward,
            propensity=propensity,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "context": list(self.context),
            "action": self.action.value,
            "reward": self.reward,
            "reward_terms": None if self.reward_terms is None else self.reward_terms.to_dict(),
            "propensity": self.propensity,
        }


class StructuralPolicy(Protocol):
    """Contrato comun entre exploracion aleatoria y politica aprendida."""

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction: ...

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None: ...


DEFAULT_RANDOM_WEIGHTS: dict[StructuralAction, float] = {
    StructuralAction.NOOP: 0.55,
    StructuralAction.WIDEN: 0.20,
    StructuralAction.ADD_BLOCK: 0.15,
    StructuralAction.PRUNE: 0.10,
}


class RandomSafePolicy:
    """Explorador ponderado reproducible, restringido por ``valid_actions``."""

    def __init__(
        self,
        seed: int,
        weights: Mapping[StructuralAction | str, float] | None = None,
    ) -> None:
        self.weights = (
            dict(DEFAULT_RANDOM_WEIGHTS) if weights is None else _coerce_weights(weights)
        )
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._last_propensity: float | None = None
        self._last_action: StructuralAction | None = None
        self._last_context: tuple[float, ...] | None = None
        self.transitions: list[TransitionRecord] = []

    @property
    def records(self) -> tuple[TransitionRecord, ...]:
        return tuple(self.transitions)

    def serialized_records(self) -> list[dict[str, object]]:
        return [record.to_dict() for record in self.transitions]

    @property
    def last_propensity(self) -> float | None:
        """Probabilidad exacta de la ultima accion sorteada."""

        return self._last_propensity

    def action_probabilities(
        self, valid_actions: tuple[StructuralAction, ...]
    ) -> dict[StructuralAction, float]:
        """Propensiones normalizadas para estimacion off-policy/IPW."""

        actions = _unique_actions(valid_actions)
        if not actions:
            raise ValueError("valid_actions cannot be empty")
        total = sum(self.weights[action] for action in actions)
        if total <= 0.0:
            if StructuralAction.NOOP not in actions:
                raise ValueError("valid actions have zero total random weight")
            return {
                action: float(action is StructuralAction.NOOP) for action in actions
            }
        return {action: self.weights[action] / total for action in actions}

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        actions = _unique_actions(valid_actions)
        probabilities = self.action_probabilities(actions)
        action_weights = [probabilities[action] for action in actions]
        total = sum(action_weights)
        threshold = self._rng.random() * total
        cumulative = 0.0
        for action, weight in zip(actions, action_weights, strict=True):
            cumulative += weight
            if threshold < cumulative:
                self._last_propensity = probabilities[action]
                self._last_action = action
                self._last_context = context
                return action
        self._last_propensity = probabilities[actions[-1]]
        self._last_action = actions[-1]
        self._last_context = context
        return actions[-1]

    def select_action(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        """Alias explicito para integraciones que no usan el Protocol."""

        return self.select(context, valid_actions)

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
        *,
        propensity: float | None = None,
    ) -> None:
        if self._last_action is not None:
            if action is not self._last_action or context != self._last_context:
                raise ValueError("observation does not match the last random selection")
            expected = self._last_propensity
            if propensity is not None and expected is not None and not math.isclose(
                propensity, expected, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("explicit propensity does not match the random selection")
            propensity = expected
        if propensity is None:
            raise ValueError("propensity is required when observe is called before select")
        self.transitions.append(
            _transition(context, action, reward, propensity=propensity)
        )
        self._last_propensity = None
        self._last_action = None
        self._last_context = None


@dataclass(frozen=True, slots=True)
class ActionRidgeModel:
    """Modelo lineal normalizado con un ajuste ridge separado por accion."""

    feature_names: tuple[str, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    coefficients: dict[StructuralAction, tuple[float, ...]]
    sample_counts: dict[StructuralAction, int]
    ridge_alpha: float
    inverse_propensity_weighting: bool = False
    maximum_importance_weight: float = 10.0
    feature_min: tuple[float, ...] | None = None
    feature_max: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        size = len(self.feature_names)
        if size == 0 or len(set(self.feature_names)) != size:
            raise ValueError("feature_names must be non-empty and unique")
        if len(self.feature_mean) != size or len(self.feature_scale) != size:
            raise ValueError("normalization vectors do not match feature_names")
        if not all(math.isfinite(value) for value in (*self.feature_mean, *self.feature_scale)):
            raise ValueError("normalization values must be finite")
        if any(value <= 0.0 for value in self.feature_scale):
            raise ValueError("feature scales must be positive")
        if not math.isfinite(self.ridge_alpha) or self.ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be finite and non-negative")
        if (
            not math.isfinite(self.maximum_importance_weight)
            or self.maximum_importance_weight < 1.0
        ):
            raise ValueError("maximum_importance_weight must be finite and at least one")
        if (self.feature_min is None) is not (self.feature_max is None):
            raise ValueError("feature_min and feature_max must be present together")
        if self.feature_min is not None and self.feature_max is not None:
            if len(self.feature_min) != size or len(self.feature_max) != size:
                raise ValueError("feature support does not match feature_names")
            if not all(
                math.isfinite(value) for value in (*self.feature_min, *self.feature_max)
            ):
                raise ValueError("feature support must be finite")
            if any(
                minimum > maximum
                for minimum, maximum in zip(
                    self.feature_min, self.feature_max, strict=True
                )
            ):
                raise ValueError("feature_min cannot exceed feature_max")
        for action in StructuralAction:
            if action not in self.coefficients or len(self.coefficients[action]) != size + 1:
                raise ValueError(f"missing/invalid coefficients for {action.value}")
            if not all(math.isfinite(value) for value in self.coefficients[action]):
                raise ValueError(f"non-finite coefficients for {action.value}")
            if self.sample_counts.get(action, -1) < 0:
                raise ValueError(f"invalid sample count for {action.value}")

    @classmethod
    def fit(
        cls,
        transitions: Sequence[TransitionRecord],
        *,
        feature_names: Sequence[str] = FEATURE_NAMES,
        ridge_alpha: float = 1.0,
        inverse_propensity_weighting: bool = False,
        maximum_importance_weight: float = 10.0,
    ) -> ActionRidgeModel:
        """Ajusta cada accion con normalizacion global, sin fuga entre recompensas."""

        names = tuple(feature_names)
        if not transitions:
            raise ValueError("at least one transition is required")
        if not math.isfinite(ridge_alpha) or ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be finite and non-negative")
        if not math.isfinite(maximum_importance_weight) or maximum_importance_weight < 1.0:
            raise ValueError("maximum_importance_weight must be finite and at least one")
        size = len(names)
        contexts = np.asarray([item.context for item in transitions], dtype=np.float64)
        if contexts.ndim != 2 or contexts.shape[1] != size:
            raise ValueError("transition contexts do not match feature_names")
        if not np.isfinite(contexts).all():
            raise ValueError("transition contexts must be finite")
        importance_weights = np.ones(len(transitions), dtype=np.float64)
        if inverse_propensity_weighting:
            propensities = [item.propensity for item in transitions]
            if any(value is None for value in propensities):
                raise ValueError("all transitions require propensity when IPW is enabled")
            importance_weights = np.asarray(
                [
                    min(1.0 / cast(float, propensity), maximum_importance_weight)
                    for propensity in propensities
                ],
                dtype=np.float64,
            )
        mean_array = np.average(contexts, axis=0, weights=importance_weights)
        centered = contexts - mean_array
        variance = np.average(centered * centered, axis=0, weights=importance_weights)
        scale_array = np.sqrt(variance)
        scale_array = np.where(scale_array > 1e-12, scale_array, 1.0)
        normalized = (contexts - mean_array) / scale_array

        coefficients: dict[StructuralAction, tuple[float, ...]] = {}
        sample_counts: dict[StructuralAction, int] = {}
        for action in StructuralAction:
            indices = [index for index, item in enumerate(transitions) if item.action is action]
            sample_counts[action] = len(indices)
            if not indices:
                coefficients[action] = (0.0,) * (size + 1)
                continue
            x_action = normalized[np.asarray(indices, dtype=np.int64)]
            y_action = np.asarray(
                [transitions[index].reward for index in indices], dtype=np.float64
            )
            action_weights = importance_weights[np.asarray(indices, dtype=np.int64)]
            action_weights = action_weights / action_weights.mean()
            design = np.column_stack((np.ones(len(indices), dtype=np.float64), x_action))
            penalty = np.eye(size + 1, dtype=np.float64) * ridge_alpha
            penalty[0, 0] = 0.0
            weighted_design = design * action_weights[:, np.newaxis]
            gram = design.T @ weighted_design + penalty
            target = design.T @ (action_weights * y_action)
            try:
                fitted = np.linalg.solve(gram, target)
            except np.linalg.LinAlgError:
                fitted = np.linalg.lstsq(gram, target, rcond=None)[0]
            coefficients[action] = tuple(float(value) for value in fitted)

        return cls(
            feature_names=names,
            feature_mean=tuple(float(value) for value in mean_array),
            feature_scale=tuple(float(value) for value in scale_array),
            coefficients=coefficients,
            sample_counts=sample_counts,
            ridge_alpha=float(ridge_alpha),
            inverse_propensity_weighting=bool(inverse_propensity_weighting),
            maximum_importance_weight=float(maximum_importance_weight),
            feature_min=tuple(float(value) for value in contexts.min(axis=0)),
            feature_max=tuple(float(value) for value in contexts.max(axis=0)),
        )

    def standardized_context(
        self,
        context: tuple[float, ...],
        *,
        feature_clip_z: float | None = None,
    ) -> NDArrayFloat:
        """Estandariza contexto y opcionalmente limita extrapolacion lineal.

        El clipping no convierte un contexto OOD en valido. ``LearnedUtilityPolicy``
        comprueba primero el soporte de descubrimiento y solo usa este limite para
        valores validos pero extremos dentro de ese soporte.
        """

        values = _validate_context(context, len(self.feature_names))
        normalized = (
            np.asarray(values, dtype=np.float64) - np.asarray(self.feature_mean, dtype=np.float64)
        ) / np.asarray(self.feature_scale, dtype=np.float64)
        if feature_clip_z is not None:
            if not math.isfinite(feature_clip_z) or feature_clip_z <= 0.0:
                raise ValueError("feature_clip_z must be finite and positive")
            normalized = np.clip(normalized, -feature_clip_z, feature_clip_z)
        return normalized

    def is_out_of_support(self, context: tuple[float, ...]) -> bool:
        """Indica OOD respecto del rango crudo observado durante descubrimiento.

        Modelos legacy no contienen estos limites y conservan el comportamiento
        historico (no pueden declarar OOD).
        """

        values = _validate_context(context, len(self.feature_names))
        if self.feature_min is None or self.feature_max is None:
            return False
        for value, minimum, maximum, scale in zip(
            values,
            self.feature_min,
            self.feature_max,
            self.feature_scale,
            strict=True,
        ):
            tolerance = 1e-12 * max(1.0, scale, abs(minimum), abs(maximum))
            if value < minimum - tolerance or value > maximum + tolerance:
                return True
        return False

    def predict(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        *,
        feature_clip_z: float | None = None,
    ) -> float:
        normalized = self.standardized_context(context, feature_clip_z=feature_clip_z)
        coefficients = self.coefficients[action]
        return float(coefficients[0] + normalized @ np.asarray(coefficients[1:]))

    def to_dict(self) -> dict[str, object]:
        """Retorna exclusivamente objetos que ``json.dumps`` puede serializar."""

        return {
            "schema_version": "1.0",
            "model_type": "per_action_normalized_ridge",
            "feature_names": list(self.feature_names),
            "feature_mean": list(self.feature_mean),
            "feature_scale": list(self.feature_scale),
            "ridge_alpha": self.ridge_alpha,
            "inverse_propensity_weighting": self.inverse_propensity_weighting,
            "maximum_importance_weight": self.maximum_importance_weight,
            "feature_min": None if self.feature_min is None else list(self.feature_min),
            "feature_max": None if self.feature_max is None else list(self.feature_max),
            "coefficients": {
                action.value: list(self.coefficients[action]) for action in StructuralAction
            },
            "sample_counts": {
                action.value: self.sample_counts[action] for action in StructuralAction
            },
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ActionRidgeModel:
        names = _string_tuple(payload.get("feature_names"), "feature_names")
        mean = _float_tuple(payload.get("feature_mean"), "feature_mean")
        scale = _float_tuple(payload.get("feature_scale"), "feature_scale")
        ridge_alpha = _finite_float(payload.get("ridge_alpha"), "ridge_alpha")
        inverse_propensity_weighting = _bool(
            payload.get("inverse_propensity_weighting", False),
            "inverse_propensity_weighting",
        )
        maximum_importance_weight = _finite_float(
            payload.get("maximum_importance_weight", 10.0),
            "maximum_importance_weight",
        )
        feature_min = _optional_float_tuple(payload.get("feature_min"), "feature_min")
        feature_max = _optional_float_tuple(payload.get("feature_max"), "feature_max")
        raw_coefficients = _mapping(payload.get("coefficients"), "coefficients")
        raw_counts = _mapping(payload.get("sample_counts"), "sample_counts")
        coefficients = {
            action: _float_tuple(raw_coefficients.get(action.value), f"coefficients.{action.value}")
            for action in StructuralAction
        }
        sample_counts = {
            action: _non_negative_int(raw_counts.get(action.value), f"sample_counts.{action.value}")
            for action in StructuralAction
        }
        return cls(
            names,
            mean,
            scale,
            coefficients,
            sample_counts,
            ridge_alpha,
            inverse_propensity_weighting,
            maximum_importance_weight,
            feature_min,
            feature_max,
        )

    @classmethod
    def from_json(cls, payload: str) -> ActionRidgeModel:
        parsed = json.loads(payload)
        if not isinstance(parsed, dict):
            raise TypeError("model JSON must contain an object")
        return cls.from_dict(cast(dict[str, object], parsed))


class LearnedUtilityPolicy:
    """Politica conservadora con clipping interno y abstencion ante OOD.

    Un contexto fuera del minimo/maximo observado en descubrimiento fuerza NOOP.
    Para un contexto dentro del soporte, cada z-score se limita a
    ``[-feature_clip_z, feature_clip_z]`` antes de estimar utilidad. Separar ambos
    mecanismos evita que el clipping oculte una extrapolacion fuera de soporte.
    """

    def __init__(
        self,
        model: ActionRidgeModel,
        *,
        margin: float = 0.0,
        min_samples_per_action: int = 1,
        feature_clip_z: float = 4.0,
    ) -> None:
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("margin must be finite and non-negative")
        if min_samples_per_action < 1:
            raise ValueError("min_samples_per_action must be positive")
        if not math.isfinite(feature_clip_z) or feature_clip_z <= 0.0:
            raise ValueError("feature_clip_z must be finite and positive")
        self.model = model
        self.margin = float(margin)
        self.min_samples_per_action = int(min_samples_per_action)
        self.feature_clip_z = float(feature_clip_z)
        self.ood_count = 0
        self.last_audit_reason: str | None = None
        self.transitions: list[TransitionRecord] = []

    @property
    def records(self) -> tuple[TransitionRecord, ...]:
        return tuple(self.transitions)

    def serialized_records(self) -> list[dict[str, object]]:
        return [record.to_dict() for record in self.transitions]

    def predict_all(self, context: tuple[float, ...]) -> dict[StructuralAction, float]:
        return {
            action: self.model.predict(
                context, action, feature_clip_z=self.feature_clip_z
            )
            for action in StructuralAction
        }

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        actions = _unique_actions(valid_actions)
        if not actions:
            raise ValueError("valid_actions cannot be empty")
        if StructuralAction.NOOP not in actions:
            raise ValueError("NOOP must be valid for conservative action selection")
        if self.model.is_out_of_support(context):
            self.ood_count += 1
            self.last_audit_reason = "OOD_FALLBACK_NOOP"
            return StructuralAction.NOOP
        noop_value = self.model.predict(
            context,
            StructuralAction.NOOP,
            feature_clip_z=self.feature_clip_z,
        )
        eligible = [
            action
            for action in actions
            if action is not StructuralAction.NOOP
            and self.model.sample_counts[action] >= self.min_samples_per_action
        ]
        if not eligible:
            self.last_audit_reason = "NO_ELIGIBLE_ACTION_FALLBACK_NOOP"
            return StructuralAction.NOOP
        predicted = {
            action: self.model.predict(
                context, action, feature_clip_z=self.feature_clip_z
            )
            for action in eligible
        }
        best = max(eligible, key=predicted.__getitem__)
        if predicted[best] > noop_value + self.margin:
            self.last_audit_reason = f"SELECTED_{best.value}"
            return best
        self.last_audit_reason = "BELOW_MARGIN_FALLBACK_NOOP"
        return StructuralAction.NOOP

    def select_action(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        return self.select(context, valid_actions)

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None:
        self.transitions.append(_transition(context, action, reward, propensity=1.0))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "1.0",
            "policy_type": "learned_utility_conservative",
            "margin": self.margin,
            "min_samples_per_action": self.min_samples_per_action,
            "feature_clip_z": self.feature_clip_z,
            "ood_count": self.ood_count,
            "last_audit_reason": self.last_audit_reason,
            "model": self.model.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> LearnedUtilityPolicy:
        model_payload = _mapping(payload.get("model"), "model")
        margin = _finite_float(payload.get("margin"), "margin")
        min_samples = _positive_int(
            payload.get("min_samples_per_action"), "min_samples_per_action"
        )
        feature_clip_z = _finite_float(payload.get("feature_clip_z", 4.0), "feature_clip_z")
        policy = cls(
            ActionRidgeModel.from_dict(model_payload),
            margin=margin,
            min_samples_per_action=min_samples,
            feature_clip_z=feature_clip_z,
        )
        policy.ood_count = _non_negative_int(payload.get("ood_count", 0), "ood_count")
        policy.last_audit_reason = _optional_string(
            payload.get("last_audit_reason"), "last_audit_reason"
        )
        return policy


def _transition(
    context: tuple[float, ...],
    action: StructuralAction,
    reward: float | RewardRecord,
    *,
    propensity: float | None = None,
) -> TransitionRecord:
    if isinstance(reward, RewardRecord):
        return TransitionRecord.from_reward_record(context, action, reward, propensity)
    return TransitionRecord(
        context=context,
        action=action,
        reward=float(reward),
        propensity=propensity,
    )


def _validate_context(context: Sequence[float], expected: int) -> tuple[float, ...]:
    if len(context) != expected:
        raise ValueError(f"expected {expected} controller features, got {len(context)}")
    values = tuple(float(value) for value in context)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("controller context must be finite")
    return values


def _unique_actions(actions: Sequence[StructuralAction]) -> tuple[StructuralAction, ...]:
    result: list[StructuralAction] = []
    for action in actions:
        if not isinstance(action, StructuralAction):
            raise TypeError("valid_actions must contain StructuralAction values")
        if action not in result:
            result.append(action)
    return tuple(result)


def _coerce_weights(
    raw: Mapping[StructuralAction | str, float],
) -> dict[StructuralAction, float]:
    result = dict.fromkeys(StructuralAction, 0.0)
    for key, value in raw.items():
        try:
            action = key if isinstance(key, StructuralAction) else StructuralAction(key)
        except ValueError as error:
            raise ValueError(f"unknown structural action weight: {key}") from error
        weight = float(value)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"weight for {action.value} must be finite and non-negative")
        result[action] = weight
    return result


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return cast(dict[str, object], value)


def _float_tuple(value: object, name: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    values = tuple(_finite_float(item, name) for item in value)
    return values


def _optional_float_tuple(value: object, name: str) -> tuple[float, ...] | None:
    if value is None:
        return None
    return _float_tuple(value, name)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a string list")
    return tuple(cast(list[str], value))


def _finite_float(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _non_negative_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: object, name: str) -> int:
    result = _non_negative_int(value, name)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


def _optional_string(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null")
    return value
