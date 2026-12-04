"""Configuración congelable de estabilidad temporal."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HomeostasisConstraints:
    minimum_maturity_age: int = 500
    minimum_diagnostic_windows: int = 3
    structural_cooldown: int = 500
    rollback_cooldown_multiplier: int = 2
    persistence_windows: int = 3
    grow_on_threshold: float = 0.65
    grow_off_threshold: float = 0.40
    prune_threshold: float = 0.65
    maximum_width_fraction: float = 0.25
    maximum_actions_per_task: int = 4
    dormant_observation_steps: int = 500
    budget_target_fraction: float = 0.85
    hard_parameter_cap: int = 1_500_000

    def __post_init__(self) -> None:
        if not 0 < self.maximum_width_fraction <= 0.25:
            raise ValueError("maximum structural magnitude cannot exceed 25%")
        if not 0 < self.budget_target_fraction < 1:
            raise ValueError("budget target must preserve a reserve below the hard cap")
