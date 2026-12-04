"""Crash-consistent commits and exclusive, process-scoped scientific workers.

An incomplete temporary file is never a result. Completed JSON is self-hashed;
checkpoints use a content-addressed tensor blob and an atomically published pointer.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import torch

from .contracts import canonical_json, canonical_sha256


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def worker_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another worker owns {path}") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_text(path: Path, text: str, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if exclusive:
            # link is an atomic, no-clobber publication (unlike exists + rename).
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: Path, payload: dict, *, exclusive: bool = False) -> None:
    unsigned = dict(payload)
    unsigned.pop("content_sha256", None)
    value = {**unsigned, "content_sha256": canonical_sha256(unsigned)}
    atomic_text(path, canonical_json(value) + "\n", exclusive=exclusive)


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or "content_sha256" not in value:
        raise ValueError(f"missing integrity envelope: {path}")
    expected = value.pop("content_sha256")
    if canonical_sha256(value) != expected:
        raise ValueError(f"content hash mismatch: {path}")
    return value


def save_checkpoint(path: Path, state: dict) -> None:
    """Retain two committed generations; a power loss can only orphan a blob."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".checkpoint.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    previous = load_json(path) if path.exists() else None
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        blob = path.parent / f"{path.stem}.{digest}.pt"
        os.replace(temporary, blob)
        fsync_directory(path.parent)
        save_json(
            path,
            {
                "blob": blob.name,
                "sha256": digest,
                "previous": None if previous is None else previous["blob"],
            },
        )
        # Only remove the explicitly recorded, superseded blob, after publication.
        if previous is not None and previous.get("previous"):
            old_name = previous["previous"]
            if Path(old_name).name != old_name:
                raise ValueError("unsafe checkpoint pointer")
            old = path.parent / old_name
            if old.name not in {blob.name, previous["blob"]}:
                old.unlink(missing_ok=True)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, *, device: torch.device) -> dict:
    pointer = load_json(path)
    if Path(pointer["blob"]).name != pointer["blob"]:
        raise ValueError("unsafe checkpoint pointer")
    blob = path.parent / pointer["blob"]
    if hashlib.sha256(blob.read_bytes()).hexdigest() != pointer["sha256"]:
        raise ValueError("checkpoint blob hash mismatch")
    return torch.load(blob, map_location=device, weights_only=True)


def derived_seed(namespace: str, *parts: object) -> int:
    """Role-addressed seeds, not colliding additive stage offsets."""
    encoded = json.dumps(["GALAXY2-R1.3", namespace, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little") % (2**62)
