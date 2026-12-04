"""IDs opacos, ordenables por tiempo y seguros para nombres de archivo."""

from __future__ import annotations

import secrets
import time
from typing import NewType

RunId = NewType("RunId", str)
EventId = NewType("EventId", str)
OrganismId = NewType("OrganismId", str)
ModuleId = NewType("ModuleId", str)


def _new_id(prefix: str) -> str:
    """Return a sortable ID without relying on process-global mutable counters."""
    timestamp_ms = time.time_ns() // 1_000_000
    return f"{prefix}_{timestamp_ms:013d}_{secrets.token_hex(6)}"


def new_run_id() -> RunId:
    return RunId(_new_id("run"))


def new_event_id() -> EventId:
    return EventId(_new_id("evt"))


def new_organism_id() -> OrganismId:
    return OrganismId(_new_id("org"))


def stable_module_id(index: int, module_type: str) -> ModuleId:
    if index < 0:
        raise ValueError("index must be non-negative")
    normalized = "".join(char.lower() if char.isalnum() else "_" for char in module_type)
    return ModuleId(f"module_{index:03d}_{normalized.strip('_')}")

