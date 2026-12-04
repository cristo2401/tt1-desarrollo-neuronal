from __future__ import annotations

import pytest

from neurodev_phase4.evaluation.task_families import TaskFamilyRegistry


def test_meta_tasks_not_used_for_fitness() -> None:
    registry = TaskFamilyRegistry()
    with pytest.raises(ValueError, match="cannot influence"):
        registry.for_selection("FMNIST_META_HELDOUT")


def test_test_tasks_never_loaded_during_evolution() -> None:
    registry = TaskFamilyRegistry()
    with pytest.raises(PermissionError, match="sealed"):
        registry.load_for_evolution("FMNIST_TEST_SEALED")


def test_evolution_tasks_are_selection_eligible() -> None:
    family = TaskFamilyRegistry().for_selection("FMNIST_EVO_5X2")
    assert family.can_influence_selection
