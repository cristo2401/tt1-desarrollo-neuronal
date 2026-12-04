"""Controles de aprendizaje serializables y acotados."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LearningControls:
    lr_multiplier: float = 1.0
    replay_ratio: float = 0.0
    group_weights: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        if not 0.5 <= self.lr_multiplier <= 2.0:
            raise ValueError("lr multiplier must remain in [0.5, 2.0]")
        if not 0 <= self.replay_ratio <= 0.5:
            raise ValueError("replay ratio must remain in [0, 0.5]")
        if any(not 0.25 <= weight <= 4.0 for _, weight in self.group_weights):
            raise ValueError("group weights must remain in [0.25, 4.0]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RegulatorObservation:
    train_loss: float
    validation_loss: float
    plateau: float
    gradient_instability: float
    forgetting: float
    interference: float
    novelty: float
    recent_mutation: float
    group_loss_gaps: tuple[tuple[int, float], ...] = ()
    group_underrepresentation: tuple[tuple[int, float], ...] = ()

    @property
    def stable(self) -> bool:
        return (
            max(
                self.plateau,
                self.gradient_instability,
                self.forgetting,
                self.interference,
                self.novelty,
                self.recent_mutation,
            )
            < 0.05
        )
