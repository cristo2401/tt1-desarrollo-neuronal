"""Controlador 4.75: seguridad de poda calibrada y crecimiento con presupuesto duro."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from neurodev_phase46.controller import RandomSafePolicy, RewardRecord, StructuralAction
from neurodev_phase47.controller import ActionForestModel, augment_context


def wilson_lower(successes: int, total: int, z: float = 1.959963984540054) -> float:
    """Límite inferior Wilson para una proporción binomial."""

    if total <= 0 or not 0 <= successes <= total:
        return 0.0
    probability = successes / total
    denominator = 1.0 + z * z / total
    centre = probability + z * z / (2.0 * total)
    radius = z * math.sqrt(
        probability * (1.0 - probability) / total + z * z / (4.0 * total * total)
    )
    return max(0.0, (centre - radius) / denominator)


@dataclass(frozen=True, slots=True)
class PruneSafetyCalibrator:
    """Umbral unidimensional aprendido con evidencia transaccional real."""

    redundancy_threshold: float
    safe_above: int
    total_above: int
    unsafe_below: int
    total_below: int
    balanced_accuracy: float
    safe_probability_lcb: float
    samples: int

    @classmethod
    def fit(
        cls,
        rows: Sequence[dict[str, Any]],
        *,
        maximum_damage: float,
    ) -> PruneSafetyCalibrator:
        selected = [row for row in rows if str(row["action"]) == "PRUNE"]
        if not selected:
            raise ValueError("prune calibrator requires PRUNE observations")
        values = [float(row["context"][7]) for row in selected]
        labels = [
            bool(
                row.get(
                    "safe_prune",
                    bool(row.get("committed", False))
                    and not bool(row.get("invalid", False))
                    and float(row.get("damage", 0.0)) <= maximum_damage,
                )
            )
            for row in selected
        ]
        positives = sum(labels)
        negatives = len(labels) - positives
        if positives == 0 or negatives == 0:
            raise ValueError("prune calibration requires safe and unsafe examples")
        ordered = sorted(set(values))
        candidates = [
            ordered[0],
            *[(a + b) / 2.0 for a, b in zip(ordered, ordered[1:], strict=False)],
        ]
        best: tuple[float, float, float] | None = None
        for threshold in candidates:
            true_positive = sum(
                label and value >= threshold for value, label in zip(values, labels, strict=True)
            )
            true_negative = sum(
                (not label) and value < threshold
                for value, label in zip(values, labels, strict=True)
            )
            balanced = 0.5 * (true_positive / positives + true_negative / negatives)
            # En empate se prefiere el umbral más alto: una poda más conservadora.
            score = (balanced, threshold, -abs(threshold - 0.5))
            if best is None or score > best:
                best = score
        if best is None:
            raise RuntimeError("no prune threshold candidate")
        threshold = best[1]
        above = [label for value, label in zip(values, labels, strict=True) if value >= threshold]
        below = [label for value, label in zip(values, labels, strict=True) if value < threshold]
        safe_above = sum(above)
        return cls(
            redundancy_threshold=threshold,
            safe_above=safe_above,
            total_above=len(above),
            unsafe_below=sum(not label for label in below),
            total_below=len(below),
            balanced_accuracy=best[0],
            safe_probability_lcb=wilson_lower(safe_above, len(above)),
            samples=len(selected),
        )

    def permits(self, redundancy: float, minimum_lcb: float) -> bool:
        return (
            math.isfinite(redundancy)
            and redundancy >= self.redundancy_threshold
            and self.safe_probability_lcb >= minimum_lcb
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "redundancy_threshold": self.redundancy_threshold,
            "safe_above": self.safe_above,
            "total_above": self.total_above,
            "unsafe_below": self.unsafe_below,
            "total_below": self.total_below,
            "balanced_accuracy": self.balanced_accuracy,
            "safe_probability_lcb": self.safe_probability_lcb,
            "samples": self.samples,
        }


@dataclass(slots=True)
class ControllerBundle:
    forest: ActionForestModel
    prune: PruneSafetyCalibrator


class ConstrainedTwoStagePolicy:
    """Poda por seguridad calibrada; crecimiento por ventaja conservadora y presupuesto."""

    def __init__(
        self,
        bundle: ControllerBundle,
        *,
        family: str,
        input_features: int,
        classes: int,
        tasks: int,
        margin: float,
        uncertainty_beta: float,
        minimum_samples_per_action: int,
        minimum_prune_safe_probability_lcb: float,
        support_tolerance_fraction: float,
        maximum_growth_actions: int,
        maximum_compute_pressure: float,
        allow_prune: bool = True,
    ) -> None:
        self.bundle = bundle
        self.family = family
        self.input_features = input_features
        self.classes = classes
        self.tasks = tasks
        self.margin = float(margin)
        self.uncertainty_beta = float(uncertainty_beta)
        self.minimum_samples_per_action = int(minimum_samples_per_action)
        self.minimum_prune_safe_probability_lcb = float(minimum_prune_safe_probability_lcb)
        self.support_tolerance_fraction = float(support_tolerance_fraction)
        self.maximum_growth_actions = int(maximum_growth_actions)
        self.maximum_compute_pressure = float(maximum_compute_pressure)
        self.allow_prune = bool(allow_prune)
        self.growth_actions = 0
        self.ood_count = 0
        self.clipped_count = 0
        self.observations = 0
        self.reason_counts: dict[str, int] = {}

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
        prepared = self._prepare_support(full)
        if prepared is None:
            self.ood_count += 1
            return self._audit("OOD_FALLBACK", StructuralAction.NOOP)
        redundancy = float(context[7])
        if (
            self.allow_prune
            and StructuralAction.PRUNE in valid_actions
            and self.bundle.prune.permits(redundancy, self.minimum_prune_safe_probability_lcb)
        ):
            return self._audit("CALIBRATED_SAFE_PRUNE", StructuralAction.PRUNE)
        growth = [
            action
            for action in valid_actions
            if action in {StructuralAction.WIDEN, StructuralAction.ADD_BLOCK}
            and self.bundle.forest.sample_counts[action] >= self.minimum_samples_per_action
        ]
        if self.growth_actions >= self.maximum_growth_actions:
            growth = []
            budget_reason = "FAMILY_GROWTH_BUDGET"
        elif float(context[6]) >= self.maximum_compute_pressure:
            growth = []
            budget_reason = "COMPUTE_ENVELOPE"
        else:
            budget_reason = "NO_GROWTH_CANDIDATE"
        if not growth:
            return self._audit(budget_reason, StructuralAction.NOOP)
        noop_mean, noop_std = self.bundle.forest.predict_distribution(
            prepared, StructuralAction.NOOP
        )
        noop_upper = noop_mean + self.uncertainty_beta * noop_std
        lower: dict[StructuralAction, float] = {}
        for action in growth:
            mean, standard = self.bundle.forest.predict_distribution(prepared, action)
            lower[action] = mean - self.uncertainty_beta * standard
        best = max(growth, key=lower.__getitem__)
        if lower[best] > noop_upper + self.margin and lower[best] > 0.0:
            self.growth_actions += 1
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

    def audit_dict(self) -> dict[str, Any]:
        return {
            "policy": "P475_TWO_STAGE_CONSTRAINED_FROZEN",
            "family": self.family,
            "growth_actions": self.growth_actions,
            "ood_count": self.ood_count,
            "clipped_count": self.clipped_count,
            "observations_without_refit": self.observations,
            "reason_counts": dict(sorted(self.reason_counts.items())),
        }

    def _prepare_support(self, context: tuple[float, ...]) -> tuple[float, ...] | None:
        model = self.bundle.forest
        values: list[float] = []
        for index, (value, minimum, maximum) in enumerate(
            zip(context, model.feature_min, model.feature_max, strict=True)
        ):
            span = max(1e-9, maximum - minimum)
            if index >= 11 and (value < minimum - 1e-12 or value > maximum + 1e-12):
                return None
            if value < minimum:
                if minimum - value > self.support_tolerance_fraction * span:
                    return None
                value = minimum
                self.clipped_count += 1
            elif value > maximum:
                if value - maximum > self.support_tolerance_fraction * span:
                    return None
                value = maximum
                self.clipped_count += 1
            values.append(value)
        return tuple(values)

    def _audit(self, reason: str, action: StructuralAction) -> StructuralAction:
        self.reason_counts[reason] = self.reason_counts.get(reason, 0) + 1
        return action


class BudgetedRandomPolicy:
    """Baseline aleatorio con el mismo máximo de crecimiento y envolvente de cómputo."""

    def __init__(
        self,
        seed: int,
        weights: Mapping[StructuralAction | str, float],
        *,
        maximum_growth_actions: int,
        maximum_compute_pressure: float,
    ) -> None:
        self.random = RandomSafePolicy(seed, weights)
        self.maximum_growth_actions = int(maximum_growth_actions)
        self.maximum_compute_pressure = float(maximum_compute_pressure)
        self.growth_actions = 0
        self._last_action: StructuralAction | None = None

    @property
    def last_propensity(self) -> float | None:
        return self.random.last_propensity

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        filtered = list(valid_actions)
        if (
            self.growth_actions >= self.maximum_growth_actions
            or float(context[6]) >= self.maximum_compute_pressure
        ):
            filtered = [
                action
                for action in filtered
                if action not in {StructuralAction.WIDEN, StructuralAction.ADD_BLOCK}
            ]
        action = self.random.select(context, tuple(filtered))
        if action in {StructuralAction.WIDEN, StructuralAction.ADD_BLOCK}:
            self.growth_actions += 1
        self._last_action = action
        return action

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None:
        if self._last_action is not action:
            raise ValueError("random observation does not match selection")
        self.random.observe(context, action, reward)
        self._last_action = None


def deterministic_seed(*parts: object) -> int:
    """Seed estable para pruebas, sin depender del hash aleatorio de Python."""

    randomizer = random.Random(":".join(str(part) for part in parts))
    return randomizer.randrange(2**31)
