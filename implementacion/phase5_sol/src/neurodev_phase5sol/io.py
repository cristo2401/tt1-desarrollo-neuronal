"""Escrituras atómicas y hashes canónicos para artefactos SOL."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


def canonical_json_bytes(payload: object) -> bytes:
    """Serializa sin depender de indentación, locale ni orden de diccionarios."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(payload: object) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: object, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    _atomic_bytes(path, encoded + b"\n")


def torch_save_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Guarda en el mismo filesystem y publica con ``os.replace``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(dict(payload), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_hashed_torch_bundle(path: Path, payload: Mapping[str, Any]) -> Path:
    """Publica checkpoint y sidecar; el sidecar siempre describe el archivo ya publicado."""

    torch_save_atomic(path, payload)
    sidecar = path.with_suffix(path.suffix + ".sha256.json")
    write_json_atomic(
        sidecar,
        {
            "schema": "phase5-sol-checkpoint-hash-v1",
            "checkpoint": path.name,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        },
    )
    return sidecar


def verify_hashed_torch_bundle(path: Path) -> dict[str, object]:
    sidecar = path.with_suffix(path.suffix + ".sha256.json")
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("checkpoint sidecar must contain an object")
    expected = raw.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("checkpoint sidecar has an invalid sha256")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"checkpoint hash mismatch: expected {expected}, found {actual}")
    size = raw.get("bytes")
    if not isinstance(size, int) or size != path.stat().st_size:
        raise ValueError("checkpoint byte count does not match its sidecar")
    return {str(key): value for key, value in raw.items()}


def _atomic_bytes(path: Path, payload: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
