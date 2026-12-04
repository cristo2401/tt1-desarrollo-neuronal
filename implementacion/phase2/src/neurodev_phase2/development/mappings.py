"""Mapping semántico que gobierna pesos, linaje y estado de AdamW."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from neurodev.observability.hashing import canonical_sha256


class MappingType(StrEnum):
    COPY = "COPY"
    DUPLICATE = "DUPLICATE"
    SPLIT = "SPLIT"
    MERGE = "MERGE"
    DROP = "DROP"
    INITIALIZE = "INITIALIZE"


class TensorOperation(StrEnum):
    COPY = "COPY"
    EXPAND = "EXPAND"
    SELECT = "SELECT"
    MERGE_GROUPS = "MERGE_GROUPS"
    INITIALIZE = "INITIALIZE"


@dataclass(frozen=True, slots=True)
class MappingEntry:
    old_parameter_id: str | None
    new_parameter_id: str | None
    mapping_type: MappingType
    old_slice: str | None = None
    new_slice: str | None = None
    parent_unit_ids: tuple[str, ...] = ()
    new_unit_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TensorRule:
    """Regla de shape usada por la transferencia de estado, nunca por heurística de shape."""

    old_name: str | None
    new_name: str
    operation: TensorOperation
    axis: int | None = None
    index_map: tuple[int, ...] = ()
    original_extent: int | None = None
    value_scales: tuple[float, ...] = ()
    groups: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class ParameterMapping:
    mutation_id: str
    entries: tuple[MappingEntry, ...]
    tensor_rules: tuple[TensorRule, ...]

    def __post_init__(self) -> None:
        new_names = [rule.new_name for rule in self.tensor_rules]
        if len(new_names) != len(set(new_names)):
            raise ValueError("each new parameter must have exactly one tensor rule")

    def validate_complete(self, old_names: set[str], new_names: set[str]) -> None:
        mapped_new = {rule.new_name for rule in self.tensor_rules}
        if mapped_new != new_names:
            raise ValueError(f"incomplete new mapping: expected {new_names}, got {mapped_new}")
        mapped_old = {rule.old_name for rule in self.tensor_rules if rule.old_name is not None}
        entry_old = {
            entry.old_parameter_id for entry in self.entries if entry.old_parameter_id is not None
        }
        if not old_names.issubset(mapped_old | entry_old):
            raise ValueError("surviving/dropped old parameters are not fully mapped")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def mapping_hash(self) -> str:
        return canonical_sha256(self)
