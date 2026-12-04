"""Checkpoint atómico y reconstrucción de una anatomía dinámica Phase 3.5."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.training.reproducibility import capture_rng_state
from neurodev_phase2.development.identity import ArchitectureSnapshot
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from torch import nn

from neurodev_phase35.control.capacity_controller import CapacityController
from neurodev_phase35.models.anatomy import ArchitectureSpec, build_model

SCHEMA_VERSION = "3.5.0"


def save_checkpoint(
    path: Path,
    *,
    organism: OrganismState,
    controller: CapacityController,
    stream_state: dict[str, Any],
    config: dict[str, Any],
    growth_events: list[dict[str, Any]],
    counters: dict[str, Any],
) -> None:
    model = cast(DynamicMLP, organism.model)
    spec = ArchitectureSpec(
        input_features=model.input_features,
        width=model.hidden_width,
        classes=model.classes,
        residual_blocks=len(model.blocks),
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "architecture_spec": spec.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": organism.optimizer.state_dict(),
        "architecture_snapshot": organism.architecture.to_dict(),
        "architecture_hash": organism.architecture.architecture_hash,
        "global_step": organism.global_step,
        "controller_state": controller.state_dict(),
        "stream_state": stream_state,
        "config": config,
        "growth_events": growth_events,
        "counters": counters,
        "rng_state": capture_rng_state(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_payload(path: Path) -> dict[str, Any]:
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported Phase 3.5 checkpoint schema")
    return payload


def restore_model(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    payload = load_payload(path)
    spec = ArchitectureSpec.from_dict(payload["architecture_spec"])
    model = build_model(spec).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    return model, payload


def snapshot_payload(snapshot: ArchitectureSnapshot) -> dict[str, Any]:
    """Helper explícito para pruebas de serialización sin depender de pickle de dataclasses."""
    return asdict(snapshot)
