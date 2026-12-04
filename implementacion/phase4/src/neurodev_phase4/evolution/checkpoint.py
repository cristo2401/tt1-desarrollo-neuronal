"""Checkpoint poblacional seguro y reanudable en estados parciales."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch

from neurodev_phase4.evolution.engine import EvolutionEngine


def save_population_checkpoint(path: Path, engine: EvolutionEngine) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(engine.state_dict(), temporary)
    temporary.replace(path)


def load_population_checkpoint(path: Path) -> EvolutionEngine:
    payload = cast(
        dict[str, Any], torch.load(path, map_location="cpu", weights_only=True)
    )
    return EvolutionEngine.from_state_dict(payload)
