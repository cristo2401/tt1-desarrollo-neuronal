"""Extra-Trees por acción con IPW, soporte congelado e incertidumbre conservadora."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from neurodev_phase46.controller import FEATURE_NAMES as BASE_FEATURE_NAMES
from neurodev_phase46.controller import RandomSafePolicy, RewardRecord, StructuralAction
from sklearn.ensemble import ExtraTreesRegressor  # type: ignore[import-untyped]

STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "input_complexity",
    "class_complexity",
    "task_complexity",
)
FEATURE_NAMES: tuple[str, ...] = (*BASE_FEATURE_NAMES, *STATIC_FEATURE_NAMES)


def augment_context(
    context: Sequence[float],
    *,
    input_features: int,
    classes: int,
    tasks: int,
) -> tuple[float, ...]:
    if len(context) != len(BASE_FEATURE_NAMES):
        raise ValueError("Phase 4.7 base context contract changed")
    values = tuple(float(value) for value in context)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("controller context must be finite")
    if input_features <= 0 or classes <= 1 or tasks <= 0:
        raise ValueError("family complexity values must be positive")
    return (
        *values,
        math.log1p(input_features) / math.log1p(4096),
        math.log1p(classes) / math.log1p(100),
        tasks / 7.0,
    )


@dataclass(frozen=True, slots=True)
class IntervalObservation:
    context: tuple[float, ...]
    action: StructuralAction
    reward: float | RewardRecord
    propensity: float
    role: str


class AlternatingRandomPolicy:
    """Explora una vez y fuerza un NOOP de recuperación en la decisión siguiente."""

    def __init__(
        self,
        seed: int,
        weights: Mapping[StructuralAction | str, float],
    ) -> None:
        self.random = RandomSafePolicy(seed, weights)
        self._random_turn = True
        self._last_propensity: float | None = None
        self._last_role: str | None = None
        self._last_context: tuple[float, ...] | None = None
        self._last_action: StructuralAction | None = None
        self.selection_roles: list[str] = []
        self.observations: list[IntervalObservation] = []

    @property
    def last_propensity(self) -> float | None:
        return self._last_propensity

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        if self._random_turn:
            action = self.random.select(context, valid_actions)
            propensity = self.random.last_propensity
            if propensity is None:
                raise RuntimeError("random exploration did not expose propensity")
            role = "RANDOM_DECISION"
        else:
            if StructuralAction.NOOP not in valid_actions:
                raise RuntimeError("NOOP must remain valid during recovery")
            action = StructuralAction.NOOP
            propensity = 1.0
            role = "RECOVERY_NOOP"
        self._last_propensity = propensity
        self._last_role = role
        self._last_context = context
        self._last_action = action
        self.selection_roles.append(role)
        self._random_turn = not self._random_turn
        return action

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None:
        if (
            self._last_role is None
            or self._last_context != context
            or self._last_action is not action
            or self._last_propensity is None
        ):
            raise ValueError("recovery observation does not match the last decision")
        if self._last_role == "RANDOM_DECISION":
            self.random.observe(context, action, reward)
        self.observations.append(
            IntervalObservation(
                context,
                action,
                reward,
                self._last_propensity,
                self._last_role,
            )
        )
        self._last_propensity = None
        self._last_role = None
        self._last_context = None
        self._last_action = None


@dataclass(slots=True)
class ActionForestModel:
    feature_names: tuple[str, ...]
    estimators: dict[StructuralAction, ExtraTreesRegressor]
    feature_min: tuple[float, ...]
    feature_max: tuple[float, ...]
    sample_counts: dict[StructuralAction, int]
    fit_config: dict[str, Any]

    @classmethod
    def fit(
        cls,
        rows: Sequence[dict[str, Any]],
        config: dict[str, Any],
    ) -> ActionForestModel:
        if not rows:
            raise ValueError("controller fit requires transitions")
        x = np.asarray([row["context"] for row in rows], dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
            raise ValueError("transition contexts violate the Phase 4.7 contract")
        estimators: dict[StructuralAction, ExtraTreesRegressor] = {}
        counts: dict[StructuralAction, int] = {}
        for index, action in enumerate(StructuralAction):
            selected = [position for position, row in enumerate(rows) if row["action"] == action]
            counts[action] = len(selected)
            if not selected:
                raise ValueError(f"missing discovery samples for {action.value}")
            indices = np.asarray(selected, dtype=np.int64)
            propensities = np.asarray(
                [float(rows[position]["propensity"]) for position in selected],
                dtype=np.float64,
            )
            if np.any(propensities <= 0.0) or np.any(propensities > 1.0):
                raise ValueError("propensities must be in (0, 1]")
            weights = np.minimum(
                1.0 / propensities,
                float(config["maximum_importance_weight"]),
            )
            weights /= weights.mean()
            estimator = ExtraTreesRegressor(
                n_estimators=int(config["n_estimators"]),
                max_depth=int(config["max_depth"]),
                min_samples_leaf=int(config["min_samples_leaf"]),
                max_features=float(config["max_features"]),
                bootstrap=bool(config["bootstrap"]),
                random_state=int(config["seed"]) + 1009 * index,
                n_jobs=1,
            )
            estimator.fit(
                x[indices],
                np.asarray([float(rows[position]["reward"]) for position in selected]),
                sample_weight=weights,
            )
            estimators[action] = estimator
        return cls(
            FEATURE_NAMES,
            estimators,
            tuple(float(value) for value in x.min(axis=0)),
            tuple(float(value) for value in x.max(axis=0)),
            counts,
            {
                key: config[key]
                for key in (
                    "algorithm",
                    "seed",
                    "n_estimators",
                    "max_depth",
                    "min_samples_leaf",
                    "max_features",
                    "bootstrap",
                    "inverse_propensity_weighting",
                    "maximum_importance_weight",
                )
            },
        )

    def is_out_of_support(self, context: tuple[float, ...]) -> bool:
        self._validate_context(context)
        return any(
            value < minimum - 1e-12 * max(1.0, abs(minimum), abs(maximum))
            or value > maximum + 1e-12 * max(1.0, abs(minimum), abs(maximum))
            for value, minimum, maximum in zip(
                context, self.feature_min, self.feature_max, strict=True
            )
        )

    def predict_distribution(
        self, context: tuple[float, ...], action: StructuralAction
    ) -> tuple[float, float]:
        self._validate_context(context)
        x = np.asarray(context, dtype=np.float64).reshape(1, -1)
        values = np.asarray(
            [float(tree.predict(x)[0]) for tree in self.estimators[action].estimators_],
            dtype=np.float64,
        )
        return float(values.mean()), float(values.std(ddof=1))

    def audit_dict(self) -> dict[str, Any]:
        import sklearn  # type: ignore[import-untyped]

        importances = {
            action.value: {
                name: float(value)
                for name, value in zip(
                    self.feature_names,
                    self.estimators[action].feature_importances_,
                    strict=True,
                )
            }
            for action in StructuralAction
        }
        return {
            "schema_version": "4.7.0",
            "model_type": "per_action_extra_trees_lcb",
            "sklearn_version": sklearn.__version__,
            "feature_names": list(self.feature_names),
            "feature_min": list(self.feature_min),
            "feature_max": list(self.feature_max),
            "sample_counts": {
                action.value: self.sample_counts[action] for action in StructuralAction
            },
            "fit_config": self.fit_config,
            "feature_importances": importances,
        }

    def _validate_context(self, context: tuple[float, ...]) -> None:
        if len(context) != len(self.feature_names) or not all(
            math.isfinite(value) for value in context
        ):
            raise ValueError("invalid Phase 4.7 context")


class ConservativeForestPolicy:
    def __init__(
        self,
        model: ActionForestModel,
        *,
        input_features: int,
        classes: int,
        tasks: int,
        margin: float,
        uncertainty_beta: float,
        minimum_samples_per_action: int,
    ) -> None:
        self.model = model
        self.input_features = input_features
        self.classes = classes
        self.tasks = tasks
        self.margin = float(margin)
        self.uncertainty_beta = float(uncertainty_beta)
        self.minimum_samples_per_action = int(minimum_samples_per_action)
        self.ood_count = 0
        self.reason_counts: dict[str, int] = {}
        self.observations = 0

    @property
    def last_propensity(self) -> float:
        return 1.0

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        full = augment_context(
            context,
            input_features=self.input_features,
            classes=self.classes,
            tasks=self.tasks,
        )
        if self.model.is_out_of_support(full):
            self.ood_count += 1
            return self._audit("OOD_FALLBACK", StructuralAction.NOOP)
        noop_mean, noop_std = self.model.predict_distribution(full, StructuralAction.NOOP)
        noop_upper = noop_mean + self.uncertainty_beta * noop_std
        eligible = [
            action
            for action in valid_actions
            if action is not StructuralAction.NOOP
            and self.model.sample_counts[action] >= self.minimum_samples_per_action
        ]
        if not eligible:
            return self._audit("NO_ELIGIBLE", StructuralAction.NOOP)
        lower: dict[StructuralAction, float] = {}
        for action in eligible:
            mean, std = self.model.predict_distribution(full, action)
            lower[action] = mean - self.uncertainty_beta * std
        best = max(eligible, key=lower.__getitem__)
        if lower[best] > noop_upper + self.margin and lower[best] > 0.0:
            return self._audit(f"SELECTED_{best.value}", best)
        return self._audit("UNCERTAIN_OR_BELOW_MARGIN", StructuralAction.NOOP)

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None:
        del context, action, reward
        self.observations += 1

    def _audit(self, reason: str, action: StructuralAction) -> StructuralAction:
        self.reason_counts[reason] = self.reason_counts.get(reason, 0) + 1
        return action


def action_from_string(value: object) -> StructuralAction:
    return StructuralAction(cast(str, value))

