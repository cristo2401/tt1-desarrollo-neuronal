"""Persistencia atómica, hashes y checkpoints reconstruibles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import torch

from neurodev_phase365.models import HeterogeneousOrganism, build_from_architecture


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_tree_hash(project: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((project / "src").rglob("*.py")):
        digest.update(str(path.relative_to(project)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_checkpoint(
    path: Path,
    model: HeterogeneousOrganism,
    *,
    config: dict[str, Any],
    stage: int,
    matrix: list[list[float]],
    tombstones: list[dict[str, Any]],
) -> None:
    payload = {
        "schema_version": "3.65.0",
        "architecture": model.architecture(),
        "model_state": model.state_dict(),
        "config": config,
        "stage": stage,
        "matrix": matrix,
        "tombstones": tombstones,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[HeterogeneousOrganism, dict[str, Any]]:
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))
    if payload.get("schema_version") != "3.65.0":
        raise ValueError("unsupported Phase 3.65 checkpoint")
    model = build_from_architecture(cast(dict[str, Any], payload["architecture"])).to(device)
    model.load_state_dict(cast(dict[str, Any], payload["model_state"]), strict=True)
    return model, payload
