"""Tipos compartidos por los morfismos."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from neurodev_phase2.development.mappings import ParameterMapping


@dataclass(frozen=True, slots=True)
class WidenRecord:
    target_module_id: str
    consumer_module_id: str
    original_width: int
    index_map: tuple[int, ...]

    @property
    def duplicate_parent_indices(self) -> tuple[int, ...]:
        return self.index_map[self.original_width :]


@dataclass(slots=True)
class MorphismResult:
    model: nn.Module
    mapping: ParameterMapping
    widen_record: WidenRecord | None = None
