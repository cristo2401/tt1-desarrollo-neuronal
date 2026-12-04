"""JSONL append-only with one atomic append per event."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from neurodev.core.events import Event


class EventStore:
    def __init__(self, path: Path, *, fsync: bool = True) -> None:
        self.path = path
        self.fsync = fsync
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: Event) -> None:
        encoded = (
            json.dumps(event.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        descriptor = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            written = os.write(descriptor, encoded)
            if written != len(encoded):
                raise OSError(f"partial event write: {written} of {len(encoded)} bytes")
            if self.fsync:
                os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def records(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        previous_timestamp = -1
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                try:
                    record: dict[str, Any] = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSONL at line {line_number}") from error
                timestamp = int(record["timestamp_ns"])
                if timestamp < previous_timestamp:
                    raise ValueError(f"events are not chronological at line {line_number}")
                previous_timestamp = timestamp
                yield record

    def validate(self) -> int:
        return sum(1 for _ in self.records())

