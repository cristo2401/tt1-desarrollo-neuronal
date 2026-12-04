"""Captura/restauración exacta de RNG para candidatos descartados."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class RNGSnapshot:
    python_state: tuple[Any, ...]
    numpy_state: tuple[object, ...]
    torch_cpu_state: torch.Tensor
    torch_cuda_states: tuple[torch.Tensor, ...]


def capture_rng() -> RNGSnapshot:
    cuda_states: tuple[torch.Tensor, ...] = ()
    if torch.cuda.is_available():
        cuda_states = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
    return RNGSnapshot(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_cpu_state=torch.get_rng_state().clone(),
        torch_cuda_states=cuda_states,
    )


def restore_rng(snapshot: RNGSnapshot) -> None:
    random.setstate(snapshot.python_state)
    np.random.set_state(snapshot.numpy_state)  # type: ignore[arg-type]
    torch.set_rng_state(snapshot.torch_cpu_state)
    if snapshot.torch_cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(list(snapshot.torch_cuda_states))
