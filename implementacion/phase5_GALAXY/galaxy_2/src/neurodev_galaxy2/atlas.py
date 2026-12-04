"""Append-only, content-addressed evidence atlas."""

from __future__ import annotations

import fcntl
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .contracts import JsonValue, as_json_mapping, canonical_json, canonical_sha256
from .durability import atomic_text

ATLAS_EVENT_SCHEMA = "phase5-galaxy2-atlas-event-v1"
ATLAS_SNAPSHOT_SCHEMA = "phase5-galaxy2-atlas-snapshot-v1"
ZERO_HASH = "0" * 64


@dataclass(frozen=True, slots=True)
class AtlasEvent:
    sequence: int
    kind: str
    payload: dict[str, JsonValue]
    previous_sha256: str
    event_sha256: str
    schema: str = ATLAS_EVENT_SCHEMA

    def unsigned_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "sequence": self.sequence,
            "kind": self.kind,
            "payload": self.payload,
            "previous_sha256": self.previous_sha256,
        }

    def to_dict(self) -> dict[str, JsonValue]:
        return {**self.unsigned_dict(), "event_sha256": self.event_sha256}


class AtlasStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.events = root / "events"
        self.programs = root / "programs"
        self.lock = root / ".append.lock"
        self.head = root / "head.json"

    def initialize(self) -> None:
        self.events.mkdir(parents=True, exist_ok=True)
        self.programs.mkdir(parents=True, exist_ok=True)
        self.lock.touch(exist_ok=True)

    def append(self, kind: str, payload: dict[str, JsonValue]) -> AtlasEvent:
        if not kind or not kind.replace("_", "").isalnum():
            raise ValueError("atlas event kind must be a non-empty identifier")
        as_json_mapping(payload)
        self.initialize()
        with self.lock.open("r+b") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            sequence, previous = self._read_head_locked()
            unsigned: dict[str, JsonValue] = {
                "schema": ATLAS_EVENT_SCHEMA,
                "sequence": sequence,
                "kind": kind,
                "payload": payload,
                "previous_sha256": previous,
            }
            event = AtlasEvent(
                sequence,
                kind,
                payload,
                previous,
                canonical_sha256(unsigned),
            )
            path = self.events / f"{sequence:012d}-{event.event_sha256}.json"
            _write_exclusive(path, canonical_json(event.to_dict()) + "\n")
            _fsync_directory(self.events)
            self._write_head_locked(sequence + 1, event.event_sha256)
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        return event

    def put_program(self, program_sha256: str, payload: dict[str, JsonValue]) -> Path:
        if len(program_sha256) != 64:
            raise ValueError("program SHA-256 must have 64 hexadecimal characters")
        int(program_sha256, 16)
        as_json_mapping(payload)
        if payload.get("canonical_program_sha256") != program_sha256:
            raise ValueError("program payload identity does not match its path")
        self.initialize()
        path = self.programs / f"{program_sha256}.json"
        encoded = canonical_json(payload) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != encoded:
                raise ValueError("attempted to change an existing atlas program")
            return path
        _write_exclusive(path, encoded)
        _fsync_directory(self.programs)
        return path

    def read_events(self) -> list[AtlasEvent]:
        if not self.events.exists():
            return []
        result: list[AtlasEvent] = []
        previous = ZERO_HASH
        for expected_sequence, path in enumerate(sorted(self.events.glob("*.json"))):
            raw = json.loads(path.read_text(encoding="utf-8"))
            payload = as_json_mapping(raw, "atlas event")
            expected_keys = {
                "schema",
                "sequence",
                "kind",
                "payload",
                "previous_sha256",
                "event_sha256",
            }
            if set(payload) != expected_keys or payload["schema"] != ATLAS_EVENT_SCHEMA:
                raise ValueError(f"invalid atlas event: {path}")
            if payload["sequence"] != expected_sequence or payload["previous_sha256"] != previous:
                raise ValueError("atlas event chain is discontinuous")
            event_payload = as_json_mapping(payload["payload"], "atlas event payload")
            unsigned: dict[str, JsonValue] = {
                "schema": ATLAS_EVENT_SCHEMA,
                "sequence": expected_sequence,
                "kind": _string(payload["kind"], "event kind"),
                "payload": event_payload,
                "previous_sha256": previous,
            }
            observed_hash = _string(payload["event_sha256"], "event sha256")
            if canonical_sha256(unsigned) != observed_hash:
                raise ValueError("atlas event hash mismatch")
            if path.name != f"{expected_sequence:012d}-{observed_hash}.json":
                raise ValueError("atlas event filename does not match payload")
            result.append(
                AtlasEvent(
                    expected_sequence,
                    _string(payload["kind"], "event kind"),
                    event_payload,
                    previous,
                    observed_hash,
                )
            )
            previous = observed_hash
        return result

    def snapshot(self, *, dependency_lock_sha256: str) -> dict[str, JsonValue]:
        events = self.read_events()
        if self.head.exists():
            next_sequence, event_head = self._read_head_locked()
            expected_head = ZERO_HASH if not events else events[-1].event_sha256
            if next_sequence != len(events) or event_head != expected_head:
                raise ValueError("atlas head is inconsistent with the verified event chain")
        programs: list[JsonValue] = []
        for path in sorted(self.programs.glob("*.json")):
            program_payload = as_json_mapping(
                json.loads(path.read_text(encoding="utf-8")), "atlas program"
            )
            canonical = _string(
                program_payload.get("canonical_program_sha256"), "canonical program sha256"
            )
            if canonical != path.stem:
                raise ValueError("atlas program filename does not match its content")
            programs.append(
                {
                    "canonical_program_sha256": canonical,
                    "file_sha256": _file_sha256(path),
                }
            )
        event_hashes: list[JsonValue] = [event.event_sha256 for event in events]
        payload: dict[str, JsonValue] = {
            "schema": ATLAS_SNAPSHOT_SCHEMA,
            "dependency_lock_sha256": dependency_lock_sha256,
            "event_count": len(events),
            "event_head_sha256": ZERO_HASH if not events else events[-1].event_sha256,
            "event_sha256s": event_hashes,
            "program_files": programs,
        }
        payload["snapshot_sha256"] = canonical_sha256(payload)
        return payload

    def _read_head_locked(self) -> tuple[int, str]:
        if self.head.exists():
            payload = as_json_mapping(
                json.loads(self.head.read_text(encoding="utf-8")), "atlas head"
            )
            if set(payload) != {"schema", "next_sequence", "event_head_sha256"}:
                raise ValueError("invalid atlas head")
            if payload["schema"] != "phase5-galaxy2-atlas-head-v1":
                raise ValueError("unexpected atlas head schema")
            sequence = payload["next_sequence"]
            previous = payload["event_head_sha256"]
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
                raise ValueError("invalid atlas head sequence")
            previous_sha = _string(previous, "atlas head sha256")
            if len(previous_sha) != 64:
                raise ValueError("invalid atlas head SHA-256")
            return sequence, previous_sha
        # One linear reconstruction is allowed when upgrading an existing
        # atlas.  Normal appends are O(1) after the head is materialized.
        existing = self.read_events()
        sequence = len(existing)
        previous = ZERO_HASH if not existing else existing[-1].event_sha256
        self._write_head_locked(sequence, previous)
        return sequence, previous

    def _write_head_locked(self, next_sequence: int, event_head_sha256: str) -> None:
        payload: dict[str, JsonValue] = {
            "schema": "phase5-galaxy2-atlas-head-v1",
            "next_sequence": next_sequence,
            "event_head_sha256": event_head_sha256,
        }
        atomic_text(self.head, canonical_json(payload) + "\n")


def _write_exclusive(path: Path, text: str) -> None:
    atomic_text(path, text, exclusive=True)


class ReplayAtlasStore(AtlasStore):
    """Replay deterministic policy decisions; never append duplicate evidence.

    Model work is restored from per-replica caches/checkpoints. Policy replay
    validates every recorded event rather than trusting a pickle or RNG guess.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.initialize()
        self._replay = self.read_events()
        self._cursor = 0
        with self.lock.open("r+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            count, sha = self._read_head_locked()
            prefix = (
                ZERO_HASH
                if count == 0
                else (self._replay[count - 1].event_sha256 if count <= len(self._replay) else None)
            )
            if sha != prefix:
                raise ValueError("atlas head does not match its durable chain")
            if count < len(self._replay):
                # A crash between atomic event publication and head publication.
                self._write_head_locked(len(self._replay), self._replay[-1].event_sha256)

    def append(self, kind: str, payload: dict[str, JsonValue]) -> AtlasEvent:
        if self._cursor < len(self._replay):
            observed = self._replay[self._cursor]
            if observed.kind != kind or canonical_json(observed.payload) != canonical_json(payload):
                raise ValueError(f"deterministic resume diverged at event {self._cursor}")
            self._cursor += 1
            return observed
        result = super().append(kind, payload)
        self._cursor += 1
        return result

    def snapshot(self, *, dependency_lock_sha256: str) -> dict[str, JsonValue]:
        if self._cursor < len(self._replay):
            raise ValueError("resume did not consume the complete prior event chain")
        return super().snapshot(dependency_lock_sha256=dependency_lock_sha256)


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _string(value: JsonValue, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value
