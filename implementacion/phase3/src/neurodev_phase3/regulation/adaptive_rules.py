"""Reglas fijas, sensibles y suavizadas; no contienen parámetros aprendidos."""

from __future__ import annotations

import math
from dataclasses import dataclass

from neurodev_phase3.regulation.controls import LearningControls, RegulatorObservation


@dataclass(frozen=True, slots=True)
class RegulatorConfig:
    smoothing: float = 0.25
    minimum_lr_multiplier: float = 0.5
    maximum_lr_multiplier: float = 2.0
    maximum_replay_ratio: float = 0.5
    minimum_sample_weight: float = 0.25
    maximum_sample_weight: float = 4.0
    lr_plateau_gain: float = 0.35
    lr_instability_gain: float = 0.90
    lr_recent_mutation_gain: float = 0.55
    replay_forgetting_gain: float = 1.8
    replay_interference_gain: float = 1.2
    replay_novelty_gain: float = 0.8
    weight_loss_gap_gain: float = 0.6
    weight_underrepresentation_gain: float = 0.8


class AdaptiveRuleRegulator:
    def __init__(self, config: RegulatorConfig | None = None) -> None:
        self.config = config or RegulatorConfig()
        self.controls = LearningControls()
        self.update_count = 0

    def update(self, observation: RegulatorObservation) -> LearningControls:
        self.update_count += 1
        if observation.stable:
            target_lr = 1.0
            target_replay = 0.0
            target_weights: dict[int, float] = {}
        else:
            log_lr = (
                self.config.lr_plateau_gain * observation.plateau
                - self.config.lr_instability_gain * observation.gradient_instability
                - self.config.lr_recent_mutation_gain * observation.recent_mutation
            )
            target_lr = _clip(
                math.exp(log_lr),
                self.config.minimum_lr_multiplier,
                self.config.maximum_lr_multiplier,
            )
            replay_pressure = max(
                0.0,
                self.config.replay_forgetting_gain * observation.forgetting
                + self.config.replay_interference_gain * observation.interference
                + self.config.replay_novelty_gain * observation.novelty,
            )
            target_replay = self.config.maximum_replay_ratio * (1 - math.exp(-replay_pressure))
            gaps = dict(observation.group_loss_gaps)
            underrepresentation = dict(observation.group_underrepresentation)
            target_weights = {
                group: _clip(
                    math.exp(
                        self.config.weight_loss_gap_gain * gaps.get(group, 0.0)
                        + self.config.weight_underrepresentation_gain
                        * underrepresentation.get(group, 0.0)
                    ),
                    self.config.minimum_sample_weight,
                    self.config.maximum_sample_weight,
                )
                for group in sorted(set(gaps) | set(underrepresentation))
            }
        beta = self.config.smoothing
        previous_weights = dict(self.controls.group_weights)
        all_groups = sorted(set(previous_weights) | set(target_weights))
        smoothed_weights = tuple(
            (
                group,
                _clip(
                    (1 - beta) * previous_weights.get(group, 1.0)
                    + beta * target_weights.get(group, 1.0),
                    self.config.minimum_sample_weight,
                    self.config.maximum_sample_weight,
                ),
            )
            for group in all_groups
        )
        self.controls = LearningControls(
            lr_multiplier=_clip(
                (1 - beta) * self.controls.lr_multiplier + beta * target_lr,
                self.config.minimum_lr_multiplier,
                self.config.maximum_lr_multiplier,
            ),
            replay_ratio=_clip(
                (1 - beta) * self.controls.replay_ratio + beta * target_replay,
                0.0,
                self.config.maximum_replay_ratio,
            ),
            group_weights=smoothed_weights,
        )
        return self.controls

    def state_dict(self) -> dict[str, object]:
        return {"controls": self.controls.to_dict(), "update_count": self.update_count}

    def load_state_dict(self, state: dict[str, object]) -> None:
        controls = state["controls"]
        if not isinstance(controls, dict):
            raise TypeError("regulator controls must be a dictionary")
        raw_group_weights = controls["group_weights"]
        if not isinstance(raw_group_weights, (list, tuple)):
            raise TypeError("group weights must be a sequence")
        parsed_group_weights: list[tuple[int, float]] = []
        for item in raw_group_weights:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise TypeError("each group weight must be a pair")
            parsed_group_weights.append((int(item[0]), float(item[1])))
        update_count = state["update_count"]
        if not isinstance(update_count, int):
            raise TypeError("update count must be an integer")
        self.controls = LearningControls(
            lr_multiplier=float(controls["lr_multiplier"]),
            replay_ratio=float(controls["replay_ratio"]),
            group_weights=tuple(parsed_group_weights),
        )
        self.update_count = update_count


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
