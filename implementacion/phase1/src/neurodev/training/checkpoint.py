"""Complete, hash-validated checkpoint save and resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from neurodev.core.budget import ResourceUsage
from neurodev.core.specs import ArchitectureSpec
from neurodev.core.state import TrainerState
from neurodev.training.reproducibility import capture_rng_state, restore_rng_state

CHECKPOINT_SCHEMA_VERSION = "1.0.0"


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    trainer_state: TrainerState,
    resource_usage: ResourceUsage,
    architecture: ArchitectureSpec,
    config_hash: str,
    scheduler: Any = None,
    amp_scaler: Any = None,
) -> None:
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
        "amp_scaler_state": None if amp_scaler is None else amp_scaler.state_dict(),
        "trainer_state": trainer_state.as_dict(),
        "resource_usage": resource_usage.as_dict(),
        "architecture_spec": architecture.to_dict(),
        "architecture_hash": architecture.architecture_hash,
        "config_hash": config_hash,
        "rng_state": capture_rng_state(),
        "current_task": trainer_state.current_task,
        "global_step": trainer_state.global_step,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    expected_architecture_hash: str,
    expected_config_hash: str,
    scheduler: Any = None,
    amp_scaler: Any = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> tuple[TrainerState, ResourceUsage]:
    # Local checkpoints are trusted experiment artifacts; weights_only=False is explicit because
    # RNG and trainer metadata are intentionally richer than tensor-only payloads.
    payload: dict[str, Any] = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("unsupported checkpoint schema")
    if payload["architecture_hash"] != expected_architecture_hash:
        raise ValueError("checkpoint architecture hash mismatch")
    if payload["config_hash"] != expected_config_hash:
        raise ValueError("checkpoint config hash mismatch")
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None:
        if payload["scheduler_state"] is None:
            raise ValueError("checkpoint has no scheduler state")
        scheduler.load_state_dict(payload["scheduler_state"])
    if amp_scaler is not None:
        if payload["amp_scaler_state"] is None:
            raise ValueError("checkpoint has no AMP scaler state")
        amp_scaler.load_state_dict(payload["amp_scaler_state"])
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return (
        TrainerState.from_dict(payload["trainer_state"]),
        ResourceUsage.from_dict(payload["resource_usage"]),
    )
