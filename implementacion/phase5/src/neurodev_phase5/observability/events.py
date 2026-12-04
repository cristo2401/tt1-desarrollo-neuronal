"""Vocabulario Phase 5 sobre EventStore append-only."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from neurodev.core.events import Event, EventType, ScopeType
from neurodev.observability.event_store import EventStore


class AnatomyEventType(StrEnum):
    MODULE_TYPE_PROPOSED = "MODULE_TYPE_PROPOSED"
    MODULE_TRIAL_STARTED = "MODULE_TRIAL_STARTED"
    MODULE_TRIAL_COMPLETED = "MODULE_TRIAL_COMPLETED"
    MODULE_TRIAL_ACCEPTED = "MODULE_TRIAL_ACCEPTED"
    MODULE_TRIAL_REJECTED = "MODULE_TRIAL_REJECTED"
    BRANCH_CREATED = "BRANCH_CREATED"
    ROUTER_CREATED = "ROUTER_CREATED"
    FUSION_CREATED = "FUSION_CREATED"
    ADAPTER_INSERTED = "ADAPTER_INSERTED"
    ROUTE_WINDOW_STARTED = "ROUTE_WINDOW_STARTED"
    ROUTE_DECISION_SUMMARY = "ROUTE_DECISION_SUMMARY"
    ROUTING_COLLAPSE_DETECTED = "ROUTING_COLLAPSE_DETECTED"
    ROUTE_POLICY_UPDATED = "ROUTE_POLICY_UPDATED"
    MODULE_SPECIALIZATION_MEASURED = "MODULE_SPECIALIZATION_MEASURED"
    MODULE_FROZEN = "MODULE_FROZEN"
    MODULE_UNFROZEN = "MODULE_UNFROZEN"
    BRANCH_DORMANT = "BRANCH_DORMANT"
    BRANCH_PRUNED = "BRANCH_PRUNED"
    ANATOMY_HISTORY_SNAPSHOT = "ANATOMY_HISTORY_SNAPSHOT"
    ANATOMY_REINITIALIZED = "ANATOMY_REINITIALIZED"
    ANATOMY_CROSS_EVALUATED = "ANATOMY_CROSS_EVALUATED"


class AnatomyEventStore:
    def __init__(self, path: Path, run_id: str, *, fsync: bool = True) -> None:
        self.store = EventStore(path, fsync=fsync)
        self.run_id = run_id

    def emit(
        self,
        event_type: AnatomyEventType,
        *,
        scope_type: ScopeType,
        scope_id: str,
        global_step: int,
        task_id: str | None = None,
        status: str = "OK",
        **payload: Any,
    ) -> None:
        self.store.append(
            Event(
                run_id=self.run_id,
                event_type=EventType(event_type.value),
                scope_type=scope_type,
                scope_id=scope_id,
                global_step=global_step,
                task_id=task_id,
                status=status,
                payload=payload,
            )
        )
