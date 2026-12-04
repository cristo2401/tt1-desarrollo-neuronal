from __future__ import annotations

import pytest
from conftest import registry_with_module

from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState


def test_birth_creates_persistent_identity() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.IMMATURE)
    module = registry.modules["plastic-1"]
    assert module.module_id == "plastic-1"
    assert module.lifecycle_state == "IMMATURE"
    assert [event.new_state.value for event in registry.history] == ["BIRTH", "IMMATURE"]
    with pytest.raises(ValueError, match="cannot be reused"):
        registry.birth(
            module_id="plastic-1",
            module_type="BLOCK",
            parent_module_ids=(),
            birth_mutation_id="duplicate",
            birth_step=2,
            unit_ids=(),
            parameter_ids=(),
        )


def test_birth_transitions_to_immature() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.IMMATURE)
    assert registry.modules["plastic-1"].lifecycle_state == "IMMATURE"
    assert registry.history[-1].previous_state is ModuleLifecycleState.BIRTH


def test_immature_cannot_be_pruned() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.IMMATURE)
    with pytest.raises(ValueError, match="invalid lifecycle transition"):
        registry.mark_dead("plastic-1", 100, ("TOO_YOUNG",))


def test_mature_can_become_dormant() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.MATURE)
    registry.mark_dormant("plastic-1", 800, ("LOW_UTILITY",))
    assert not registry.modules["plastic-1"].active
    registry.reactivate("plastic-1", 900, ("DAMAGE_DETECTED",))
    assert registry.modules["plastic-1"].active
    registry.mark_dormant("plastic-1", 1000, ("LOW_UTILITY",))
    registry.mark_dead("plastic-1", 1600, ("ABSENCE_SAFE",))
    assert registry.modules["plastic-1"].lifecycle_state == "DEAD"
    assert "plastic-1" in registry.retired_ids


def test_dormant_can_reactivate() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.DORMANT)
    registry.reactivate("plastic-1", 900, ("DAMAGE_DETECTED",))
    assert registry.modules["plastic-1"].lifecycle_state == "MATURE"


def test_dormant_can_be_compacted_to_dead() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.DORMANT)
    registry.mark_dead("plastic-1", 1600, ("ABSENCE_SAFE",))
    assert registry.modules["plastic-1"].lifecycle_state == "DEAD"


def test_protected_module_cannot_die() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.MATURE, protected=True)
    with pytest.raises(ValueError, match="protected"):
        registry.mark_dormant("plastic-1", 800, ("INVALID",))


def test_maturation_requires_age_and_diagnostic_windows() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.IMMATURE, birth_step=100)
    registry.modules["plastic-1"].diagnostic_windows = 2
    assert not registry.mature_if_ready("plastic-1", 700, 500, 3)
    registry.modules["plastic-1"].diagnostic_windows = 3
    assert registry.mature_if_ready("plastic-1", 700, 500, 3)


def test_lifecycle_state_roundtrip_preserves_history() -> None:
    registry = registry_with_module(state=ModuleLifecycleState.DORMANT)
    restored = LifecycleRegistry.from_state_dict(registry.state_dict())
    assert restored.state_dict() == registry.state_dict()
