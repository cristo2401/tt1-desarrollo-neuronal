"""Identidad persistente de un módulo plástico o cohorte de crecimiento."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class PlasticModule:
    module_id: str
    module_type: str
    parent_module_ids: tuple[str, ...]
    birth_mutation_id: str
    birth_step: int
    unit_ids: tuple[str, ...]
    parameter_ids: tuple[str, ...]
    lifecycle_state: str
    protected: bool = False
    active: bool = True
    runtime_path: str | None = None
    cohort_indices: tuple[int, ...] = ()
    reason_born: tuple[str, ...] = ()
    diagnostic_windows: int = 0
    dormant_since_step: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
