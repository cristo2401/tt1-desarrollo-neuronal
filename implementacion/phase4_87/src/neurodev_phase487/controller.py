"""Guardia de soporte explícita para políticas heredadas 4.75."""

from __future__ import annotations

from typing import Any

from neurodev_phase46.controller import RewardRecord, StructuralAction
from neurodev_phase47.controller import augment_context
from neurodev_phase475.controller import ConstrainedTwoStagePolicy


class SupportSanitizedPolicy:
    """Evita consultar el regresor 4.75 fuera de su soporte declarado."""

    def __init__(
        self,
        base: ConstrainedTwoStagePolicy,
        *,
        input_features: int,
        classes: int,
        tasks: int,
    ) -> None:
        self.base = base
        self.input_features = int(input_features)
        self.classes = int(classes)
        self.tasks = int(tasks)
        self.support_fallbacks = 0
        self.observations = 0
        self.reason_counts: dict[str, int] = {}
        self.action_sequence: list[str] = []
        self._delegated = False
        self._last_action: StructuralAction | None = None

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
        if not self._inside_support(full):
            self.support_fallbacks += 1
            self._delegated = False
            action = StructuralAction.NOOP
            reason = "PREMODEL_SUPPORT_FALLBACK"
        else:
            self._delegated = True
            action = self.base.select(context, valid_actions)
            reason = f"DELEGATED_{action.value}"
        self._last_action = action
        self.reason_counts[reason] = self.reason_counts.get(reason, 0) + 1
        self.action_sequence.append(action.value)
        return action

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None:
        if self._last_action is not action:
            raise ValueError("sanitized observation does not match selection")
        if self._delegated:
            self.base.observe(context, action, reward)
        self.observations += 1
        self._last_action = None
        self._delegated = False

    def audit_dict(self) -> dict[str, Any]:
        base = self.base.audit_dict()
        return {
            "policy": "P487_SUPPORT_SANITIZED_P475",
            "family": base["family"],
            "growth_actions": base["growth_actions"],
            "ood_count": base["ood_count"],
            "support_fallbacks": self.support_fallbacks,
            "clipped_count": base["clipped_count"],
            "observations_without_refit": self.observations,
            "reason_counts": dict(sorted(self.reason_counts.items())),
            "action_sequence": self.action_sequence,
        }

    def _inside_support(self, context: tuple[float, ...]) -> bool:
        model = self.base.bundle.forest
        tolerance = self.base.support_tolerance_fraction
        for index, (value, minimum, maximum) in enumerate(
            zip(context, model.feature_min, model.feature_max, strict=True)
        ):
            span = max(1e-9, maximum - minimum)
            if index >= 11 and (value < minimum - 1e-12 or value > maximum + 1e-12):
                return False
            if value < minimum and minimum - value > tolerance * span:
                return False
            if value > maximum and value - maximum > tolerance * span:
                return False
        return True
