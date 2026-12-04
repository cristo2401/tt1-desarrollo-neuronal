"""Disparador preregistrado que combina infraajuste presente y presión de memoria."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Diagnostic:
    step: int
    metric: float
    target: float
    plateau: bool
    retention_loss: float
    persistent: int
    grow: bool
    reason: str


class GrowthController:
    def __init__(
        self,
        widths: tuple[int, ...],
        *,
        warmup: int,
        cooldown: int,
        persistence: int,
        plateau_window: int,
        plateau_relative_improvement: float,
        retention_trigger: float,
    ) -> None:
        self.widths = widths
        self.warmup = warmup
        self.cooldown = cooldown
        self.persistence = persistence
        self.plateau_window = plateau_window
        self.plateau_relative_improvement = plateau_relative_improvement
        self.retention_trigger = retention_trigger
        self.used = 0
        self.last_growth = -10**9
        self.consecutive = 0
        self.history: deque[float] = deque(maxlen=plateau_window)

    def start_stage(self) -> None:
        self.used = 0
        self.consecutive = 0
        self.history.clear()
        self.last_growth = -10**9

    def diagnose(
        self, step: int, metric: float, target: float, retention_loss: float
    ) -> Diagnostic:
        self.history.append(metric)
        plateau = False
        if len(self.history) == self.plateau_window:
            base = max(abs(self.history[0]), 1e-6)
            plateau = (
                (max(self.history) - self.history[0]) / base
                < self.plateau_relative_improvement
            )
        underfit = metric < target
        pressure = (underfit and plateau) or retention_loss >= self.retention_trigger
        self.consecutive = self.consecutive + 1 if pressure else 0
        eligible = (
            step >= self.warmup
            and step - self.last_growth >= self.cooldown
            and self.consecutive >= self.persistence
            and self.used < len(self.widths)
        )
        reason = "RETENTION" if retention_loss >= self.retention_trigger else "UNDERFIT_PLATEAU"
        if not pressure:
            reason = "NO_PRESSURE"
        elif not eligible:
            reason = "PERSISTENCE_OR_COOLDOWN"
        return Diagnostic(
            step,
            metric,
            target,
            plateau,
            retention_loss,
            self.consecutive,
            eligible,
            reason,
        )

    def commit(self, step: int) -> int:
        if self.used >= len(self.widths):
            raise RuntimeError("growth ladder exhausted")
        width = self.widths[self.used]
        self.used += 1
        self.last_growth = step
        self.consecutive = 0
        return width
