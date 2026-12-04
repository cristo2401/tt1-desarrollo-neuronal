"""Persistencia e histéresis deterministas para evitar flip-flops."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class PersistenceTracker:
    required_windows: int
    counts: dict[str, int] = field(default_factory=dict)

    def observe(self, key: str, active: bool) -> bool:
        self.counts[key] = self.counts.get(key, 0) + 1 if active else 0
        return self.counts[key] >= self.required_windows


@dataclass(slots=True)
class HysteresisLatch:
    on_threshold: float
    off_threshold: float
    active: bool = False

    def __post_init__(self) -> None:
        if self.on_threshold <= self.off_threshold:
            raise ValueError("hysteresis on threshold must exceed off threshold")

    def update(self, value: float) -> bool:
        if not self.active and value >= self.on_threshold:
            self.active = True
        elif self.active and value <= self.off_threshold:
            self.active = False
        return self.active
