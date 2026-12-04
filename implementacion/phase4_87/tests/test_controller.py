from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from neurodev_phase46.controller import StructuralAction

from neurodev_phase487.controller import SupportSanitizedPolicy


class FakeBase:
    def __init__(self) -> None:
        forest = SimpleNamespace(feature_min=(0.0,) * 14, feature_max=(1.0,) * 14)
        self.bundle = SimpleNamespace(forest=forest)
        self.support_tolerance_fraction = 0.1
        self.selected = 0
        self.observed = 0

    def select(self, context: Any, valid: Any) -> StructuralAction:
        del context, valid
        self.selected += 1
        return StructuralAction.WIDEN

    def observe(self, context: Any, action: Any, reward: Any) -> None:
        del context, action, reward
        self.observed += 1

    def audit_dict(self) -> dict[str, Any]:
        return {
            "family": "toy",
            "growth_actions": self.selected,
            "ood_count": 0,
            "clipped_count": 0,
        }


def test_guard_blocks_static_ood_before_model() -> None:
    base = FakeBase()
    policy = SupportSanitizedPolicy(cast(Any, base), input_features=100_000, classes=2, tasks=2)
    context = (0.0,) * 11
    action = policy.select(context, (StructuralAction.NOOP, StructuralAction.WIDEN))
    assert action is StructuralAction.NOOP
    assert base.selected == 0
    policy.observe(context, action, 0.0)
    assert base.observed == 0
    assert policy.audit_dict()["support_fallbacks"] == 1


def test_guard_delegates_inside_support() -> None:
    base = FakeBase()
    policy = SupportSanitizedPolicy(cast(Any, base), input_features=1, classes=2, tasks=1)
    context = (0.5,) * 11
    action = policy.select(context, (StructuralAction.NOOP, StructuralAction.WIDEN))
    assert action is StructuralAction.WIDEN
    policy.observe(context, action, 0.0)
    assert base.selected == base.observed == 1
