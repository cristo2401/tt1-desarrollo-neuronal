"""Vocabulario Phase 3 adaptado al EventStore estable de Phase 1."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from neurodev.core.events import Event, EventType, ScopeType
from neurodev.observability.event_store import EventStore


class VitalEventType(StrEnum):
    MODULE_BORN = "MODULE_BORN"
    MODULE_IMMATURE = "MODULE_IMMATURE"
    MODULE_MATURED = "MODULE_MATURED"
    MODULE_DORMANT = "MODULE_DORMANT"
    MODULE_REACTIVATED = "MODULE_REACTIVATED"
    MODULE_DEAD = "MODULE_DEAD"
    DIAGNOSTIC_SNAPSHOT = "DIAGNOSTIC_SNAPSHOT"
    INTERVENTION_STARTED = "INTERVENTION_STARTED"
    INTERVENTION_COMPLETED = "INTERVENTION_COMPLETED"
    DEVELOPMENT_STATE_OBSERVED = "DEVELOPMENT_STATE_OBSERVED"
    DEVELOPMENT_ACTION_PROPOSED = "DEVELOPMENT_ACTION_PROPOSED"
    DEVELOPMENT_ACTION_MASKED = "DEVELOPMENT_ACTION_MASKED"
    DEVELOPMENT_ACTION_EXECUTED = "DEVELOPMENT_ACTION_EXECUTED"
    HOMEOSTASIS_COOLDOWN_STARTED = "HOMEOSTASIS_COOLDOWN_STARTED"
    HOMEOSTASIS_THRESHOLD_CROSSED = "HOMEOSTASIS_THRESHOLD_CROSSED"
    REGULATOR_OBSERVED = "REGULATOR_OBSERVED"
    REGULATOR_UPDATED = "REGULATOR_UPDATED"
    REPLAY_RATIO_CHANGED = "REPLAY_RATIO_CHANGED"
    SAMPLE_WEIGHTS_CHANGED = "SAMPLE_WEIGHTS_CHANGED"
    LR_MULTIPLIER_CHANGED = "LR_MULTIPLIER_CHANGED"


class VitalEventStore:
    def __init__(self, path: Path, run_id: str) -> None:
        self.store = EventStore(path)
        self.run_id = run_id

    def emit(
        self,
        event_type: VitalEventType,
        *,
        scope_id: str,
        global_step: int,
        task_id: str | None = None,
        **payload: Any,
    ) -> None:
        self.store.append(
            Event(
                run_id=self.run_id,
                event_type=EventType(event_type.value),
                scope_type=ScopeType.MODULE,
                scope_id=scope_id,
                global_step=global_step,
                task_id=task_id,
                payload=payload,
            )
        )
