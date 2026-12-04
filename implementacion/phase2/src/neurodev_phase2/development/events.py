"""Eventos finos de una transacción estructural."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from neurodev.core.events import Event, EventType, ScopeType
from neurodev.observability.event_store import EventStore


class StructuralEventType(StrEnum):
    STRUCTURE_PROPOSED = "STRUCTURE_PROPOSED"
    STRUCTURE_REJECTED = "STRUCTURE_REJECTED"
    CANDIDATE_BUILT = "CANDIDATE_BUILT"
    PARAMETERS_MAPPED = "PARAMETERS_MAPPED"
    OPTIMIZER_MIGRATED = "OPTIMIZER_MIGRATED"
    SHADOW_VALIDATION_STARTED = "SHADOW_VALIDATION_STARTED"
    SHADOW_VALIDATION_PASSED = "SHADOW_VALIDATION_PASSED"
    SHADOW_VALIDATION_FAILED = "SHADOW_VALIDATION_FAILED"
    STRUCTURE_COMMITTED = "STRUCTURE_COMMITTED"
    STRUCTURE_ROLLED_BACK = "STRUCTURE_ROLLED_BACK"


@dataclass(frozen=True, slots=True)
class StructuralEvent:
    event_type: StructuralEventType
    mutation_id: str
    payload: dict[str, Any] = field(default_factory=dict)


class InMemoryStructuralEvents:
    def __init__(self) -> None:
        self.events: list[StructuralEvent] = []

    def emit(self, event_type: StructuralEventType, mutation_id: str, **payload: Any) -> None:
        self.events.append(StructuralEvent(event_type, mutation_id, payload))


class StructuralEventSink(Protocol):
    def emit(self, event_type: StructuralEventType, mutation_id: str, **payload: Any) -> None: ...


class JsonlStructuralEvents:
    """Adaptador append-only al esquema estable creado en Phase 1."""

    def __init__(self, path: Path, run_id: str, global_step: int = 0) -> None:
        self.store = EventStore(path)
        self.run_id = run_id
        self.global_step = global_step

    def emit(self, event_type: StructuralEventType, mutation_id: str, **payload: Any) -> None:
        self.store.append(
            Event(
                run_id=self.run_id,
                event_type=EventType(event_type.value),
                scope_type=ScopeType.ORGANISM,
                scope_id=mutation_id,
                global_step=self.global_step,
                payload={"mutation_id": mutation_id, **payload},
            )
        )
