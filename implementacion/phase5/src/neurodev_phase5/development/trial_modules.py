"""Ciclo de vida de módulos trial bajo presupuesto fijo."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TrialOutcome(StrEnum):
    PENDING = "PENDING"
    MATURE = "MATURE"
    WIDEN = "WIDEN"
    DORMANT = "DORMANT"
    PRUNE = "PRUNE"


@dataclass(slots=True)
class TrialModuleState:
    module_id: str
    born_step: int
    budget_steps: int
    max_parameters: int
    minimum_traffic: float
    protected: bool = True
    traffic_windows: int = 0
    active_windows: int = 0
    outcome: TrialOutcome = TrialOutcome.PENDING

    def observe(self, active: bool) -> None:
        if self.outcome is not TrialOutcome.PENDING:
            raise RuntimeError("completed trial cannot receive observations")
        self.traffic_windows += 1
        self.active_windows += int(active)

    @property
    def observed_traffic(self) -> float:
        if not self.traffic_windows:
            return 0.0
        return self.active_windows / self.traffic_windows

    def complete(self, utility: float, shock: float) -> TrialOutcome:
        if self.observed_traffic + 1e-12 < self.minimum_traffic:
            self.outcome = TrialOutcome.DORMANT
        elif utility > 0.5 and shock < 0.05:
            self.outcome = TrialOutcome.WIDEN
        elif utility > 0.0 and shock < 0.10:
            self.outcome = TrialOutcome.MATURE
        else:
            self.outcome = TrialOutcome.PRUNE
        self.protected = False
        return self.outcome
