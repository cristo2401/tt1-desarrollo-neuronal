"""Matriz causal módulo-tarea y especialización por entropía."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class ModuleTaskContribution:
    module_id: str
    task_id: str
    quality_active: float
    quality_disabled: float

    @property
    def contribution(self) -> float:
        return self.quality_active - self.quality_disabled


def specialization_score(contributions: tuple[float, ...]) -> float:
    positive = [max(0.0, value) for value in contributions]
    total = sum(positive)
    if len(positive) <= 1 or total <= 1e-12:
        return 0.0
    probabilities = [value / total for value in positive if value > 0]
    entropy = -sum(value * math.log(value) for value in probabilities)
    return 1.0 - entropy / math.log(len(positive))


def state_preserving_intervention(
    model: nn.Module,
    intervention: Any,
    measure: Any,
) -> tuple[float, float]:
    model_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    torch_rng = torch.random.get_rng_state().clone()
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    active = float(measure())
    try:
        intervention()
        disabled = float(measure())
    finally:
        model.load_state_dict(model_state)
        torch.random.set_rng_state(torch_rng)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    return active, disabled
