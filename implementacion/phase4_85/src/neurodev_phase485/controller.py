"""Conservative Fitted Q Iteration y política epsilon-greedy con shield 4.75."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from neurodev_phase4.genome.decoder import decode_genome
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase46.controller import FEATURE_NAMES as BASE_FEATURE_NAMES
from neurodev_phase46.controller import RewardRecord, StructuralAction
from neurodev_phase47.controller import FEATURE_NAMES as PHASE47_FEATURE_NAMES
from neurodev_phase47.controller import augment_context
from neurodev_phase475.controller import ControllerBundle, PruneSafetyCalibrator
from sklearn.ensemble import ExtraTreesRegressor  # type: ignore[import-untyped]

GENOME_FEATURE_NAMES: tuple[str, ...] = (
    "genome_growth_threshold",
    "genome_widen_units",
    "genome_lr_minimum",
    "genome_lr_maximum",
    "genome_replay_maximum",
    "genome_novelty_gate",
    "genome_forgetting_gate",
    "genome_target_utilization",
)
FEATURE_NAMES: tuple[str, ...] = (*PHASE47_FEATURE_NAMES, *GENOME_FEATURE_NAMES)


def genome_context(genome: TypedGenome) -> tuple[float, ...]:
    """Resumen fenotípico heredable, normalizado y pequeño para el estado RL."""

    decoded = decode_genome(genome)
    controller = decoded.development.controller
    regulator = decoded.learning.regulator
    return (
        controller.growth_threshold / 0.85,
        controller.default_widen_units / 32.0,
        regulator.minimum_lr_multiplier / 0.95,
        regulator.maximum_lr_multiplier / 2.0,
        regulator.maximum_replay_ratio,
        decoded.learning.novelty_gate,
        decoded.learning.forgetting_gate,
        decoded.resource.target_parameter_utilization,
    )


def augment_state(
    context: Sequence[float],
    *,
    input_features: int,
    classes: int,
    tasks: int,
    genome_features: Sequence[float],
) -> tuple[float, ...]:
    base = augment_context(
        context,
        input_features=input_features,
        classes=classes,
        tasks=tasks,
    )
    inherited = tuple(float(value) for value in genome_features)
    if len(inherited) != len(GENOME_FEATURE_NAMES) or not all(
        math.isfinite(value) for value in inherited
    ):
        raise ValueError("invalid genome feature contract")
    return (*base, *inherited)


@dataclass(slots=True)
class FittedQModel:
    estimators: dict[StructuralAction, ExtraTreesRegressor]
    feature_low: tuple[float, ...]
    feature_high: tuple[float, ...]
    feature_min: tuple[float, ...]
    feature_max: tuple[float, ...]
    sample_counts: dict[StructuralAction, int]
    gamma: float
    iterations: int
    fit_config: dict[str, Any]
    target_history: list[dict[str, float]]
    reward_scale_by_family: dict[str, float]

    @classmethod
    def fit(cls, rows: Sequence[dict[str, Any]], config: dict[str, Any]) -> FittedQModel:
        if not rows:
            raise ValueError("FQI requires transitions")
        x = np.asarray([row["context"] for row in rows], dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
            raise ValueError("FQI context contract violated")
        raw_rewards = np.asarray([float(row["reward"]) for row in rows], dtype=np.float64)
        if not np.isfinite(raw_rewards).all():
            raise ValueError("FQI rewards must be finite")
        reward_scale_by_family = _reward_scales(rows, raw_rewards, config)
        rewards = np.asarray(
            [
                raw_rewards[index] / reward_scale_by_family[str(row["family"])]
                for index, row in enumerate(rows)
            ],
            dtype=np.float64,
        )
        targets = rewards.copy()
        gamma = float(config["discount"])
        iterations = int(config["iterations"])
        clip = float(config["target_clip"])
        estimators: dict[StructuralAction, ExtraTreesRegressor] = {}
        history: list[dict[str, float]] = []
        counts = {
            action: sum(str(row["action"]) == action.value for row in rows)
            for action in StructuralAction
        }
        if any(count == 0 for count in counts.values()):
            raise ValueError("FQI requires samples for every structural action")
        for iteration in range(iterations):
            estimators = _fit_action_models(x, rows, targets, config, iteration)
            history.append(
                {
                    "iteration": float(iteration + 1),
                    "target_mean": float(targets.mean()),
                    "target_sd": float(targets.std(ddof=1)),
                    "target_min": float(targets.min()),
                    "target_max": float(targets.max()),
                }
            )
            if iteration + 1 == iterations:
                break
            updated = rewards.copy()
            successor_indices = [
                index
                for index, row in enumerate(rows)
                if not bool(row.get("done", False)) and row.get("next_context") is not None
            ]
            if not successor_indices:
                targets = rewards.copy()
                continue
            successor_position = {
                row_index: position for position, row_index in enumerate(successor_indices)
            }
            next_x = np.asarray(
                [rows[index]["next_context"] for index in successor_indices], dtype=np.float64
            )
            distributions = {
                action: _tree_distribution_batch(estimator, next_x)
                for action, estimator in estimators.items()
            }
            for index in successor_indices:
                row = rows[index]
                position = successor_position[index]
                valid = [StructuralAction(str(value)) for value in row["next_valid_actions"]]
                values = [
                    distributions[action][0][position]
                    - float(config["target_uncertainty_beta"]) * distributions[action][1][position]
                    for action in valid
                    if action in estimators
                ]
                if values:
                    updated[index] += gamma * max(values)
            targets = np.clip(updated, -clip, clip)
        low = np.quantile(x, float(config["support_quantile_low"]), axis=0)
        high = np.quantile(x, float(config["support_quantile_high"]), axis=0)
        return cls(
            estimators=estimators,
            feature_low=tuple(float(value) for value in low),
            feature_high=tuple(float(value) for value in high),
            feature_min=tuple(float(value) for value in x.min(axis=0)),
            feature_max=tuple(float(value) for value in x.max(axis=0)),
            sample_counts=counts,
            gamma=gamma,
            iterations=iterations,
            fit_config={
                key: config[key]
                for key in (
                    "algorithm",
                    "seed",
                    "discount",
                    "iterations",
                    "n_estimators",
                    "fit_jobs",
                    "max_depth",
                    "min_samples_leaf",
                    "max_features",
                    "bootstrap",
                    "maximum_importance_weight",
                    "target_uncertainty_beta",
                    "target_clip",
                    "family_balance_power",
                    "online_weight",
                    "reward_scale_quantile",
                    "reward_scale_floor",
                )
            },
            target_history=history,
            reward_scale_by_family=reward_scale_by_family,
        )

    def predict_distribution(
        self, context: tuple[float, ...], action: StructuralAction
    ) -> tuple[float, float]:
        if len(context) != len(FEATURE_NAMES) or not all(math.isfinite(value) for value in context):
            raise ValueError("invalid FQI context")
        return _tree_distribution(
            self.estimators[action], np.asarray(context, dtype=np.float64).reshape(1, -1)
        )

    def audit_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "4.85.0",
            "algorithm": "genome_conditioned_residual_fqi_extra_trees",
            "feature_names": list(FEATURE_NAMES),
            "feature_low": list(self.feature_low),
            "feature_high": list(self.feature_high),
            "feature_min": list(self.feature_min),
            "feature_max": list(self.feature_max),
            "sample_counts": {
                action.value: self.sample_counts[action] for action in StructuralAction
            },
            "gamma": self.gamma,
            "iterations": self.iterations,
            "fit_config": self.fit_config,
            "target_history": self.target_history,
            "reward_scale_by_family": self.reward_scale_by_family,
            "feature_importances": {
                action.value: {
                    name: float(value)
                    for name, value in zip(
                        FEATURE_NAMES,
                        self.estimators[action].feature_importances_,
                        strict=True,
                    )
                }
                for action in StructuralAction
            },
        }


@dataclass(slots=True)
class RLControllerBundle:
    q: FittedQModel
    prune: PruneSafetyCalibrator
    teacher: ControllerBundle


class SafeFQIPolicy:
    def __init__(
        self,
        bundle: RLControllerBundle,
        *,
        family: str,
        input_features: int,
        classes: int,
        tasks: int,
        genome_features: tuple[float, ...],
        selection_uncertainty_beta: float,
        margin: float,
        teacher_override_tolerance: float,
        teacher_uncertainty_beta: float,
        teacher_margin: float,
        teacher_minimum_samples_per_action: int,
        teacher_support_tolerance_fraction: float,
        minimum_prune_safe_probability_lcb: float,
        maximum_growth_actions: int,
        maximum_compute_pressure: float,
        epsilon: float = 0.0,
        seed: int = 0,
    ) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0,1]")
        self.bundle = bundle
        self.family = family
        self.input_features = input_features
        self.classes = classes
        self.tasks = tasks
        self.genome_features = genome_features
        self.beta = float(selection_uncertainty_beta)
        self.margin = float(margin)
        self.teacher_override_tolerance = float(teacher_override_tolerance)
        self.teacher_beta = float(teacher_uncertainty_beta)
        self.teacher_margin = float(teacher_margin)
        self.teacher_minimum_samples = int(teacher_minimum_samples_per_action)
        self.teacher_support_tolerance = float(teacher_support_tolerance_fraction)
        self.minimum_prune_lcb = float(minimum_prune_safe_probability_lcb)
        self.maximum_growth_actions = int(maximum_growth_actions)
        self.maximum_compute_pressure = float(maximum_compute_pressure)
        self.epsilon = float(epsilon)
        self.random = random.Random(seed)
        self.growth_actions = 0
        self.ood_count = 0
        self.clipped_decisions = 0
        self.clipped_features = 0
        self.exploratory_selections = 0
        self.teacher_fallbacks = 0
        self.rl_structural_selections = 0
        self.observations = 0
        self.reason_counts: dict[str, int] = {}
        self.action_sequence: list[str] = []
        self._last_context: tuple[float, ...] | None = None
        self._last_action: StructuralAction | None = None
        self._last_propensity: float | None = None

    @property
    def last_propensity(self) -> float | None:
        return self._last_propensity

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        full = augment_state(
            context,
            input_features=self.input_features,
            classes=self.classes,
            tasks=self.tasks,
            genome_features=self.genome_features,
        )
        prepared = self._prepare(full)
        if prepared is None:
            self.ood_count += 1
            return self._record(context, StructuralAction.NOOP, 1.0, "STATIC_OOD_FALLBACK")
        candidates = self._safe_candidates(context, valid_actions)
        teacher = self._teacher_action(full[: len(PHASE47_FEATURE_NAMES)], candidates)
        greedy = self._greedy(prepared, candidates, teacher)
        action = greedy
        explored = False
        if self.epsilon > 0.0 and self.random.random() < self.epsilon:
            action = self.random.choice(candidates)
            explored = True
            self.exploratory_selections += 1
        propensity = self.epsilon / len(candidates)
        if action is greedy:
            propensity += 1.0 - self.epsilon
        if action in {StructuralAction.WIDEN, StructuralAction.ADD_BLOCK}:
            self.growth_actions += 1
        reason = f"EPSILON_{action.value}" if explored else f"GREEDY_{action.value}"
        return self._record(context, action, propensity, reason)

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None:
        del reward
        if self._last_context != context or self._last_action is not action:
            raise ValueError("FQI observation does not match last selection")
        self.observations += 1
        self._last_context = None
        self._last_action = None
        self._last_propensity = None

    def audit_dict(self) -> dict[str, Any]:
        return {
            "policy": "P485_SAFE_CONSERVATIVE_FQI_FROZEN",
            "family": self.family,
            "epsilon": self.epsilon,
            "growth_actions": self.growth_actions,
            "ood_count": self.ood_count,
            "clipped_decisions": self.clipped_decisions,
            "clipped_features": self.clipped_features,
            "exploratory_selections": self.exploratory_selections,
            "teacher_fallbacks": self.teacher_fallbacks,
            "rl_structural_selections": self.rl_structural_selections,
            "genome_features": list(self.genome_features),
            "observations_without_refit": self.observations,
            "reason_counts": dict(sorted(self.reason_counts.items())),
            "action_sequence": self.action_sequence,
        }

    def _prepare(self, context: tuple[float, ...]) -> tuple[float, ...] | None:
        q = self.bundle.q
        # Complejidad estática fuera del soporte absoluto es OOD. El genoma se
        # recorta porque los perfiles evaluados ya fueron vistos en currículo.
        for index in range(len(BASE_FEATURE_NAMES), len(PHASE47_FEATURE_NAMES)):
            if (
                context[index] < q.feature_min[index] - 1e-12
                or context[index] > q.feature_max[index] + 1e-12
            ):
                return None
        clipped = []
        changed = 0
        for value, low, high in zip(context, q.feature_low, q.feature_high, strict=True):
            bounded = min(high, max(low, value))
            changed += int(abs(bounded - value) > 1e-12)
            clipped.append(bounded)
        if changed:
            self.clipped_decisions += 1
            self.clipped_features += changed
        return tuple(clipped)

    def _safe_candidates(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> list[StructuralAction]:
        candidates = [StructuralAction.NOOP]
        for action in valid_actions:
            if action is StructuralAction.NOOP:
                continue
            if action is StructuralAction.PRUNE:
                if self.bundle.prune.permits(float(context[7]), self.minimum_prune_lcb):
                    candidates.append(action)
                continue
            if (
                action in {StructuralAction.WIDEN, StructuralAction.ADD_BLOCK}
                and self.growth_actions < self.maximum_growth_actions
                and float(context[6]) < self.maximum_compute_pressure
            ):
                candidates.append(action)
        return candidates

    def _greedy(
        self,
        context: tuple[float, ...],
        candidates: list[StructuralAction],
        teacher: StructuralAction,
    ) -> StructuralAction:
        distributions = {
            action: self.bundle.q.predict_distribution(context, action) for action in candidates
        }
        lower = {
            action: mean - self.beta * standard
            for action, (mean, standard) in distributions.items()
        }
        best = max(candidates, key=lower.__getitem__)
        noop_mean, noop_std = distributions[StructuralAction.NOOP]
        noop_upper = noop_mean + self.beta * noop_std
        if best is not StructuralAction.NOOP and lower[best] > noop_upper + self.margin:
            self.rl_structural_selections += 1
            return best
        if teacher is not StructuralAction.NOOP:
            teacher_mean, teacher_std = distributions[teacher]
            teacher_lower = teacher_mean - self.beta * teacher_std
            if teacher_lower >= noop_upper - self.teacher_override_tolerance:
                self.teacher_fallbacks += 1
                return teacher
        return StructuralAction.NOOP

    def _teacher_action(
        self,
        context: tuple[float, ...],
        candidates: list[StructuralAction],
    ) -> StructuralAction:
        if StructuralAction.PRUNE in candidates:
            return StructuralAction.PRUNE
        growth = [
            action
            for action in candidates
            if action in {StructuralAction.WIDEN, StructuralAction.ADD_BLOCK}
            and self.bundle.teacher.forest.sample_counts[action] >= self.teacher_minimum_samples
        ]
        if not growth:
            return StructuralAction.NOOP
        model = self.bundle.teacher.forest
        prepared: list[float] = []
        for index, (value, minimum, maximum) in enumerate(
            zip(context, model.feature_min, model.feature_max, strict=True)
        ):
            span = max(1e-9, maximum - minimum)
            if index >= len(BASE_FEATURE_NAMES) and (
                value < minimum - 1e-12 or value > maximum + 1e-12
            ):
                return StructuralAction.NOOP
            if value < minimum:
                if minimum - value > self.teacher_support_tolerance * span:
                    return StructuralAction.NOOP
                value = minimum
            elif value > maximum:
                if value - maximum > self.teacher_support_tolerance * span:
                    return StructuralAction.NOOP
                value = maximum
            prepared.append(value)
        teacher_context = tuple(prepared)
        noop_mean, noop_std = model.predict_distribution(teacher_context, StructuralAction.NOOP)
        noop_upper = noop_mean + self.teacher_beta * noop_std
        lower: dict[StructuralAction, float] = {}
        for action in growth:
            mean, standard = model.predict_distribution(teacher_context, action)
            lower[action] = mean - self.teacher_beta * standard
        best = max(growth, key=lower.__getitem__)
        if lower[best] > noop_upper + self.teacher_margin and lower[best] > 0.0:
            return best
        return StructuralAction.NOOP

    def _record(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        propensity: float,
        reason: str,
    ) -> StructuralAction:
        self._last_context = context
        self._last_action = action
        self._last_propensity = propensity
        self.reason_counts[reason] = self.reason_counts.get(reason, 0) + 1
        self.action_sequence.append(action.value)
        return action


def _fit_action_models(
    x: np.ndarray,
    rows: Sequence[dict[str, Any]],
    targets: np.ndarray,
    config: dict[str, Any],
    iteration: int,
) -> dict[StructuralAction, ExtraTreesRegressor]:
    estimators: dict[StructuralAction, ExtraTreesRegressor] = {}
    for action_index, action in enumerate(StructuralAction):
        indices = np.asarray(
            [index for index, row in enumerate(rows) if str(row["action"]) == action.value],
            dtype=np.int64,
        )
        propensities = np.asarray(
            [float(rows[int(index)]["propensity"]) for index in indices], dtype=np.float64
        )
        if np.any(propensities <= 0.0) or np.any(propensities > 1.0):
            raise ValueError("FQI propensities must be in (0,1]")
        weights = np.minimum(1.0 / propensities, float(config["maximum_importance_weight"]))
        groups = [
            (
                str(rows[int(index)]["family"]),
                str(rows[int(index)].get("genome_profile", "neutral")),
            )
            for index in indices
        ]
        group_counts = {group: groups.count(group) for group in set(groups)}
        maximum_group = max(group_counts.values())
        balance_power = float(config["family_balance_power"])
        balance = np.asarray(
            [(maximum_group / group_counts[group]) ** balance_power for group in groups],
            dtype=np.float64,
        )
        origin = np.asarray(
            [
                float(config["online_weight"])
                if "CURRICULUM" in str(rows[int(index)].get("origin", ""))
                else 1.0
                for index in indices
            ],
            dtype=np.float64,
        )
        weights *= balance * origin
        weights /= weights.mean()
        estimator = ExtraTreesRegressor(
            n_estimators=int(config["n_estimators"]),
            max_depth=int(config["max_depth"]),
            min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=float(config["max_features"]),
            bootstrap=bool(config["bootstrap"]),
            random_state=int(config["seed"]) + 1009 * action_index + 7919 * iteration,
            n_jobs=int(config["fit_jobs"]),
        )
        estimator.fit(x[indices], targets[indices], sample_weight=weights)
        estimators[action] = estimator
    return estimators


def _reward_scales(
    rows: Sequence[dict[str, Any]], rewards: np.ndarray, config: dict[str, Any]
) -> dict[str, float]:
    floor = float(config["reward_scale_floor"])
    quantile = float(config["reward_scale_quantile"])
    families = sorted({str(row["family"]) for row in rows})
    result: dict[str, float] = {}
    for family in families:
        values = np.abs(
            np.asarray(
                [rewards[index] for index, row in enumerate(rows) if str(row["family"]) == family],
                dtype=np.float64,
            )
        )
        result[family] = max(floor, float(np.quantile(values, quantile)))
    return result


def _tree_distribution(estimator: ExtraTreesRegressor, x: np.ndarray) -> tuple[float, float]:
    values = np.asarray(
        [float(tree.predict(x)[0]) for tree in estimator.estimators_], dtype=np.float64
    )
    return float(values.mean()), float(values.std(ddof=1))


def _tree_distribution_batch(
    estimator: ExtraTreesRegressor, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray([tree.predict(x) for tree in estimator.estimators_], dtype=np.float64)
    return values.mean(axis=0), values.std(axis=0, ddof=1)
