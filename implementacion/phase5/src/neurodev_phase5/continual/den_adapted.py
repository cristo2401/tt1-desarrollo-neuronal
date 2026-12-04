"""DEN_ADAPTED: expansión selectiva documentada, no reproducción exacta de DEN."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DENAdaptedDecision:
    expand: bool
    units: int
    reason: str


class DENAdapted:
    exact_den_reproduction = False
    baseline_id = "DEN_ADAPTED"

    def __init__(self, loss_threshold: float = 0.15, expansion_units: int = 8) -> None:
        self.loss_threshold = loss_threshold
        self.expansion_units = expansion_units

    def propose(
        self, validation_loss_increase: float, budget_available: bool
    ) -> DENAdaptedDecision:
        expand = validation_loss_increase >= self.loss_threshold and budget_available
        return DENAdaptedDecision(
            expand,
            self.expansion_units if expand else 0,
            "SELECTIVE_EXPANSION" if expand else "REUSE_CURRENT_CAPACITY",
        )
