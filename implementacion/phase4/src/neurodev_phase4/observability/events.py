"""Vocabulario Phase 4 sobre el EventStore append-only de Phase 1."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from neurodev.core.events import Event, EventType, ScopeType
from neurodev.observability.event_store import EventStore


class EvolutionEventType(StrEnum):
    GENOME_CREATED = "GENOME_CREATED"
    GENOME_DECODED = "GENOME_DECODED"
    GENOME_EVALUATION_STARTED = "GENOME_EVALUATION_STARTED"
    ORGANISM_BORN = "ORGANISM_BORN"
    LIFETIME_COMPLETED = "LIFETIME_COMPLETED"
    FITNESS_COMPUTED = "FITNESS_COMPUTED"
    PARETO_RANK_ASSIGNED = "PARETO_RANK_ASSIGNED"
    PARENT_SELECTED = "PARENT_SELECTED"
    GENOME_MUTATED = "GENOME_MUTATED"
    ELITE_COPIED = "ELITE_COPIED"
    LINEAGE_CREATED = "LINEAGE_CREATED"
    LINEAGE_EXTINCT = "LINEAGE_EXTINCT"
    MIGRATION_PROPOSED = "MIGRATION_PROPOSED"
    MIGRATION_COMMITTED = "MIGRATION_COMMITTED"
    MIGRATION_REJECTED = "MIGRATION_REJECTED"
    QD_CELL_CREATED = "QD_CELL_CREATED"
    QD_CELL_REPLACED = "QD_CELL_REPLACED"
    GENERATION_STARTED = "GENERATION_STARTED"
    GENERATION_COMMITTED = "GENERATION_COMMITTED"
    GENERATION_RESUMED = "GENERATION_RESUMED"
    META_PROBE_STARTED = "META_PROBE_STARTED"
    META_PROBE_COMPLETED = "META_PROBE_COMPLETED"
    EVOLVABILITY_PROBE_COMPLETED = "EVOLVABILITY_PROBE_COMPLETED"


class EvolutionEventStore:
    def __init__(self, path: Path, run_id: str, *, fsync: bool = True) -> None:
        self.store = EventStore(path, fsync=fsync)
        self.run_id = run_id

    def emit(
        self,
        event_type: EvolutionEventType,
        *,
        scope_type: ScopeType,
        scope_id: str,
        generation: int,
        island_id: str | None = None,
        status: str = "OK",
        reason: str | None = None,
        **payload: Any,
    ) -> None:
        self.store.append(
            Event(
                run_id=self.run_id,
                event_type=EventType(event_type.value),
                scope_type=scope_type,
                scope_id=scope_id,
                generation=generation,
                island_id=island_id,
                status=status,
                reason=reason,
                payload=payload,
            )
        )
