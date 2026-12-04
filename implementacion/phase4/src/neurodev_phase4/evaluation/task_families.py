"""Particiones disjuntas: evolución, meta y test sellado."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TaskPartition(StrEnum):
    EVO = "T_EVO"
    META = "T_META"
    TEST = "T_TEST"


@dataclass(frozen=True, slots=True)
class TaskFamily:
    family_id: str
    partition: TaskPartition
    conditions: tuple[str, ...]

    @property
    def can_influence_selection(self) -> bool:
        return self.partition is TaskPartition.EVO


FROZEN_TASK_FAMILIES = (
    TaskFamily(
        "FMNIST_EVO_5X2",
        TaskPartition.EVO,
        ("balanced", "imbalance_5_to_1", "small_rotations"),
    ),
    TaskFamily(
        "FMNIST_META_HELDOUT",
        TaskPartition.META,
        ("new_class_pairs", "heldout_orders", "imbalance_10_to_1", "heldout_angles"),
    ),
    TaskFamily(
        "FMNIST_TEST_SEALED",
        TaskPartition.TEST,
        ("official_test", "never_for_selection_or_tuning"),
    ),
)


class TaskFamilyRegistry:
    def __init__(self, families: tuple[TaskFamily, ...] = FROZEN_TASK_FAMILIES) -> None:
        self._families = {family.family_id: family for family in families}
        partitions = {family.partition for family in families}
        if partitions != set(TaskPartition):
            raise ValueError("registry must define evo, meta and sealed test partitions")

    def get(self, family_id: str) -> TaskFamily:
        return self._families[family_id]

    def for_selection(self, family_id: str) -> TaskFamily:
        family = self.get(family_id)
        if not family.can_influence_selection:
            raise ValueError(f"{family.partition.value} cannot influence evolutionary fitness")
        return family

    def load_for_evolution(self, family_id: str) -> TaskFamily:
        family = self.get(family_id)
        if family.partition is TaskPartition.TEST:
            raise PermissionError("sealed test tasks cannot be loaded during evolution")
        return family
