"""Checkpoint estructural atómico para estados estáticos o entrenados."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.training.reproducibility import capture_rng_state, restore_rng_state

from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.morphisms.base import WidenRecord

CHECKPOINT_SCHEMA_VERSION = "2.0.0"


def save_structural_checkpoint(
    path: Path,
    state: OrganismState,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model": state.model.state_dict(),
            "optimizer": state.optimizer.state_dict(),
            "architecture": state.architecture.to_dict(),
            "architecture_hash": state.architecture.architecture_hash,
            "global_step": state.global_step,
            "trainer_counters": state.trainer_counters,
            "scheduler_state": state.scheduler_state,
            "amp_scaler_state": state.amp_scaler_state,
            "widen_records": {name: asdict(record) for name, record in state.widen_records.items()},
            "rng_state": capture_rng_state(),
            "metadata": metadata or {},
        },
        temporary,
    )
    temporary.replace(path)


def load_checkpoint_payload(path: Path) -> dict[str, Any]:
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))
    if payload.get("schema_version") not in {None, CHECKPOINT_SCHEMA_VERSION}:
        raise ValueError("unsupported structural checkpoint schema")
    return payload


def restore_structural_checkpoint(
    path: Path, state: OrganismState, *, restore_rng: bool = True
) -> OrganismState:
    """Restore tensors and auxiliary state into a structurally compatible organism."""
    payload = load_checkpoint_payload(path)
    if payload["architecture_hash"] != state.architecture.architecture_hash:
        raise ValueError("checkpoint architecture hash does not match the provided structure")
    state.model.load_state_dict(payload["model"], strict=True)
    state.optimizer.load_state_dict(payload["optimizer"])
    state.global_step = int(payload["global_step"])
    state.trainer_counters = dict(payload["trainer_counters"])
    state.scheduler_state = payload["scheduler_state"]
    state.amp_scaler_state = payload["amp_scaler_state"]
    state.widen_records = {
        name: WidenRecord(
            target_module_id=record["target_module_id"],
            consumer_module_id=record["consumer_module_id"],
            original_width=int(record["original_width"]),
            index_map=tuple(record["index_map"]),
        )
        for name, record in payload.get("widen_records", {}).items()
    }
    if restore_rng and "rng_state" in payload:
        restore_rng_state(payload["rng_state"])
    return state
