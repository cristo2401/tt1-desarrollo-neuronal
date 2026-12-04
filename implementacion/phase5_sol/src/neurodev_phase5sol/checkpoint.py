"""Checkpoint SOL reanudable con RNG, configuración y procedencia verificables."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from neurodev_phase5sol.io import (
    canonical_json_sha256,
    verify_hashed_torch_bundle,
    write_hashed_torch_bundle,
)


@dataclass(frozen=True, slots=True)
class TrainingCursor:
    stage: str
    seed: int
    family_index: int
    update: int
    examples_or_interactions: int

    def __post_init__(self) -> None:
        if not self.stage:
            raise ValueError("checkpoint cursor stage cannot be empty")
        if min(self.family_index, self.update, self.examples_or_interactions) < 0:
            raise ValueError("checkpoint cursor counters cannot be negative")

    def to_dict(self) -> dict[str, int | str]:
        return {
            "stage": self.stage,
            "seed": self.seed,
            "family_index": self.family_index,
            "update": self.update,
            "examples_or_interactions": self.examples_or_interactions,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> TrainingCursor:
        return cls(
            stage=_require_str(payload, "stage"),
            seed=_require_int(payload, "seed"),
            family_index=_require_int(payload, "family_index"),
            update=_require_int(payload, "update"),
            examples_or_interactions=_require_int(payload, "examples_or_interactions"),
        )


def model_state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(payload: Mapping[str, Any]) -> None:
    random.setstate(cast(tuple[Any, ...], payload["python"]))
    numpy_state = cast(
        tuple[str, NDArray[np.uint32], int, int, float], payload["numpy"]
    )
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(cast(Tensor, payload["torch_cpu"]))
    cuda_states = cast(list[Tensor], payload["torch_cuda"])
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(cuda_states)


def save_training_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cursor: TrainingCursor,
    resolved_config: Mapping[str, Any],
    dataset_hashes: Mapping[str, str],
    blueprint_hash: str,
    extra_state: Mapping[str, Any] | None = None,
) -> Path:
    if len(blueprint_hash) != 64:
        raise ValueError("blueprint_hash must be a SHA-256 hex digest")
    config = dict(resolved_config)
    payload: dict[str, Any] = {
        "schema": "phase5-sol-resumable-checkpoint-v1",
        "cursor": cursor.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": capture_rng_state(),
        "resolved_config": config,
        "resolved_config_sha256": canonical_json_sha256(config),
        "dataset_hashes": dict(sorted(dataset_hashes.items())),
        "blueprint_hash": blueprint_hash,
        "model_state_sha256": model_state_sha256(model),
        "extra_state": {} if extra_state is None else dict(extra_state),
    }
    return write_hashed_torch_bundle(path, payload)


def load_training_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_config: Mapping[str, Any],
    expected_dataset_hashes: Mapping[str, str],
    expected_blueprint_hash: str,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> tuple[TrainingCursor, dict[str, Any]]:
    verify_hashed_torch_bundle(path)
    raw = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(raw, dict) or raw.get("schema") != "phase5-sol-resumable-checkpoint-v1":
        raise ValueError("unsupported SOL checkpoint schema")
    payload = cast(dict[str, Any], raw)
    config_hash = canonical_json_sha256(dict(expected_config))
    if payload.get("resolved_config_sha256") != config_hash:
        raise ValueError("resolved configuration does not match checkpoint")
    if payload.get("dataset_hashes") != dict(sorted(expected_dataset_hashes.items())):
        raise ValueError("dataset hashes do not match checkpoint")
    if payload.get("blueprint_hash") != expected_blueprint_hash:
        raise ValueError("algebra blueprint does not match checkpoint")
    model.load_state_dict(cast(dict[str, Tensor], payload["model_state_dict"]))
    optimizer.load_state_dict(cast(dict[str, Any], payload["optimizer_state_dict"]))
    if model_state_sha256(model) != payload.get("model_state_sha256"):
        raise ValueError("restored model state hash does not match checkpoint")
    if restore_rng:
        restore_rng_state(cast(dict[str, Any], payload["rng_state"]))
    cursor_raw = payload.get("cursor")
    if not isinstance(cursor_raw, dict):
        raise TypeError("checkpoint cursor must be an object")
    extra = payload.get("extra_state")
    if not isinstance(extra, dict):
        raise TypeError("checkpoint extra_state must be an object")
    return TrainingCursor.from_dict(cast(dict[str, object], cursor_raw)), cast(
        dict[str, Any], extra
    )


def _require_str(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string")
    return value


def _require_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{key} must be an integer")
    return value
