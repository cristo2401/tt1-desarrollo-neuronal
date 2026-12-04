"""Familias P5 disjuntas para evolución, meta y test sellado."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Phase5Partition(StrEnum):
    EVO = "T_EVO_P5"
    META = "T_META_P5"
    TEST = "T_TEST_P5"


@dataclass(frozen=True, slots=True)
class Phase5TaskFamily:
    family_id: str
    partition: Phase5Partition
    conditions: tuple[str, ...]

    @property
    def can_select(self) -> bool:
        return self.partition is Phase5Partition.EVO


FAMILIES = (
    Phase5TaskFamily(
        "P5_STRUCTURAL_EVO",
        Phase5Partition.EVO,
        ("known_orders", "known_durations", "cifar_evo_combinations"),
    ),
    Phase5TaskFamily(
        "P5_STRUCTURAL_META",
        Phase5Partition.META,
        ("new_orders", "new_mixes", "new_durations", "heldout_perturbations"),
    ),
    Phase5TaskFamily(
        "P5_STRUCTURAL_TEST",
        Phase5Partition.TEST,
        ("sealed_families", "never_for_tuning_stopping_or_thresholds"),
    ),
)


class Phase5TaskRegistry:
    def __init__(self) -> None:
        self.families = {family.family_id: family for family in FAMILIES}

    def for_selection(self, family_id: str) -> Phase5TaskFamily:
        family = self.families[family_id]
        if not family.can_select:
            raise ValueError("only T_EVO_P5 may influence selection")
        return family

    def load_during_search(self, family_id: str) -> Phase5TaskFamily:
        family = self.families[family_id]
        if family.partition is Phase5Partition.TEST:
            raise PermissionError("T_TEST_P5 is sealed during development and evolution")
        return family
