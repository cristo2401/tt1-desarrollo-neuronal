"""Scheduler RNG serializable para random-route y reanudación exacta."""

from __future__ import annotations

import random
from typing import Any


class RouteScheduler:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self.decisions = 0

    def next_random_route(self, branches: int, top_k: int = 1) -> tuple[int, ...]:
        if not 1 <= top_k <= branches:
            raise ValueError("invalid random route top-k")
        self.decisions += 1
        return tuple(sorted(self._rng.sample(range(branches), top_k)))

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "rng_state": self._rng.getstate(),
            "decisions": self.decisions,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if int(payload["seed"]) != self.seed:
            raise ValueError("route scheduler seed mismatch")
        self._rng.setstate(payload["rng_state"])
        self.decisions = int(payload["decisions"])
