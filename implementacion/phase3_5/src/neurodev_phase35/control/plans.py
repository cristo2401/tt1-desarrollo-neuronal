"""Planes pareados derivados sólo de la trayectoria adaptativa de la misma semilla."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from neurodev_phase35.models.anatomy import ArchitectureSpec, closest_compute_spec


@dataclass(frozen=True, slots=True)
class ScheduledGrowth:
    step: int
    action: str
    target_spec: ArchitectureSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "action": self.action,
            "target_spec": self.target_spec.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PairedControlPlan:
    schema_version: str
    seed: int
    adaptive_run_id: str
    initial_spec: ArchitectureSpec
    final_spec: ArchitectureSpec
    compute_matched_spec: ArchitectureSpec
    adaptive_training_macs: int
    yoked_schedule: tuple[ScheduledGrowth, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "adaptive_run_id": self.adaptive_run_id,
            "initial_spec": self.initial_spec.to_dict(),
            "final_spec": self.final_spec.to_dict(),
            "compute_matched_spec": self.compute_matched_spec.to_dict(),
            "adaptive_training_macs": self.adaptive_training_macs,
            "yoked_schedule": [item.to_dict() for item in self.yoked_schedule],
        }

    @classmethod
    def load(cls, path: Path) -> PairedControlPlan:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            schema_version=str(payload["schema_version"]),
            seed=int(payload["seed"]),
            adaptive_run_id=str(payload["adaptive_run_id"]),
            initial_spec=ArchitectureSpec.from_dict(payload["initial_spec"]),
            final_spec=ArchitectureSpec.from_dict(payload["final_spec"]),
            compute_matched_spec=ArchitectureSpec.from_dict(payload["compute_matched_spec"]),
            adaptive_training_macs=int(payload["adaptive_training_macs"]),
            yoked_schedule=tuple(
                ScheduledGrowth(
                    step=int(item["step"]),
                    action=str(item["action"]),
                    target_spec=ArchitectureSpec.from_dict(item["target_spec"]),
                )
                for item in payload["yoked_schedule"]
            ),
        )


def build_paired_control_plan(
    adaptive_summary: dict[str, Any],
    *,
    total_steps: int,
    minimum_gap_steps: int,
    compute_relative_tolerance: float,
    search_samples: int,
    maximum_width: int,
    hard_parameter_cap: int,
) -> PairedControlPlan:
    actions = [item for item in adaptive_summary["growth_events"] if item["committed"]]
    initial = ArchitectureSpec.from_dict(adaptive_summary["architecture_initial"])
    final = ArchitectureSpec.from_dict(adaptive_summary["architecture_final"])
    average_forward_macs = (
        int(adaptive_summary["training_macs_total"])
        / int(adaptive_summary["batch_size"])
        / 3
        / total_steps
    )
    compute_spec = closest_compute_spec(
        target_macs_per_step=average_forward_macs,
        input_features=initial.input_features,
        classes=initial.classes,
        minimum_width=initial.width,
        maximum_width=maximum_width,
        maximum_blocks=final.residual_blocks,
        hard_parameter_cap=hard_parameter_cap,
    )
    specs = [initial] + [
        ArchitectureSpec.from_dict(action["target_spec"]) for action in actions
    ]
    adaptive_steps = [int(action["step"]) for action in actions]
    scheduled_steps = _compute_matched_yoked_steps(
        specs,
        adaptive_steps,
        total_steps=total_steps,
        minimum_gap_steps=minimum_gap_steps,
        relative_tolerance=compute_relative_tolerance,
        search_samples=search_samples,
        seed=int(adaptive_summary["seed"]),
    )
    schedule = tuple(
        ScheduledGrowth(
            step=step,
            action=str(action["action"]),
            target_spec=ArchitectureSpec.from_dict(action["target_spec"]),
        )
        for step, action in zip(scheduled_steps, actions, strict=True)
    )
    return PairedControlPlan(
        schema_version="3.5.0",
        seed=int(adaptive_summary["seed"]),
        adaptive_run_id=str(adaptive_summary["run_id"]),
        initial_spec=initial,
        final_spec=final,
        compute_matched_spec=compute_spec,
        adaptive_training_macs=int(adaptive_summary["training_macs_total"]),
        yoked_schedule=schedule,
    )


def save_plan(plan: PairedControlPlan, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _compute_matched_yoked_steps(
    specs: list[ArchitectureSpec],
    adaptive_steps: list[int],
    *,
    total_steps: int,
    minimum_gap_steps: int,
    relative_tolerance: float,
    search_samples: int,
    seed: int,
) -> list[int]:
    actions = len(adaptive_steps)
    if actions == 0:
        return []
    if len(specs) != actions + 1:
        raise ValueError("yoked specs must contain one state per trajectory interval")
    quantum = 100
    if minimum_gap_steps % quantum or total_steps % quantum:
        raise ValueError("yoked schedule requires step and gap multiples of 100")
    minimum_units = minimum_gap_steps // quantum
    total_units = total_steps // quantum
    required = minimum_units * (actions + 1)
    if required > total_units:
        raise ValueError("lifetime is too short for a cooldown-safe yoked schedule")
    adaptive_durations = _durations(adaptive_steps, total_steps)
    target_compute = sum(
        duration * spec.forward_macs_per_example
        for duration, spec in zip(adaptive_durations, specs, strict=True)
    )
    rng = np.random.default_rng(seed + 35_000)
    slack = total_units - required
    best: tuple[float, float, list[int]] | None = None
    for _ in range(search_samples):
        probabilities = rng.dirichlet(np.full(actions + 1, 0.55))
        allocation = rng.multinomial(slack, probabilities)
        durations = ((allocation + minimum_units) * quantum).tolist()
        steps = np.cumsum(durations[:-1]).astype(int).tolist()
        compute = sum(
            duration * spec.forward_macs_per_example
            for duration, spec in zip(durations, specs, strict=True)
        )
        relative_error = abs(compute - target_compute) / target_compute
        distance = sum(abs(left - right) for left, right in zip(steps, adaptive_steps, strict=True))
        # Primero exige match de cómputo; entre empates elige el calendario más distinto.
        feasible_penalty = 0.0 if relative_error <= relative_tolerance else 1.0
        score = (feasible_penalty + relative_error, -float(distance), steps)
        if best is None or score[:2] < best[:2]:
            best = score
    if best is None:
        raise RuntimeError("failed to construct yoked schedule")
    return best[2]


def _durations(action_steps: list[int], total_steps: int) -> list[int]:
    boundaries = [0, *action_steps, total_steps]
    durations = [after - before for before, after in pairwise(boundaries)]
    if min(durations) < 0 or sum(durations) != total_steps:
        raise ValueError("invalid adaptive action chronology")
    return durations
