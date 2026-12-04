"""Selección manual/reproducible de unidades; no contiene heurísticas aprendidas."""

from __future__ import annotations

import random

from neurodev_phase2.development.actions import DuplicateSelection


def select_parent_indices(
    width: int,
    additions: int,
    mode: DuplicateSelection,
    fixed_indices: tuple[int, ...] = (),
    seed: int = 0,
) -> tuple[int, ...]:
    if width <= 0 or additions <= 0:
        raise ValueError("width and additions must be positive")
    if mode is DuplicateSelection.FIXED_INDICES:
        if not fixed_indices:
            raise ValueError("FIXED_INDICES requires at least one index")
        if any(index < 0 or index >= width for index in fixed_indices):
            raise ValueError("fixed duplicate index is outside the layer")
        return tuple(fixed_indices[index % len(fixed_indices)] for index in range(additions))
    if mode is DuplicateSelection.SEEDED_RANDOM:
        generator = random.Random(seed)
        return tuple(generator.randrange(width) for _ in range(additions))
    if mode is DuplicateSelection.FIRST_K:
        return tuple(index % width for index in range(additions))
    if mode is DuplicateSelection.ROUND_ROBIN:
        return tuple(index % width for index in range(additions))
    raise ValueError(f"unsupported duplicate selection {mode}")
