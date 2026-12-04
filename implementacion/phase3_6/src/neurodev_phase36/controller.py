"""Disparador permisivo: observa overfitting, pero no lo usa como veto."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class TriggerDiagnostic:
    task_id: int
    local_step: int
    train_metric_ema: float
    development_loss: float
    development_metric: float
    previous_task_retention_pressure: float
    generalization_gap: float
    plateau_score: float
    underfit_score: float
    pressure: float
    evidence: bool
    persistence: int
    grow: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


class MemoryGrowthController:
    def __init__(
        self,
        *,
        warmup_steps: int,
        cooldown_steps: int,
        persistence_windows: int,
        plateau_window: int,
        plateau_relative_improvement: float,
        target_metric: float,
        pressure_threshold: float,
        branch_widths: tuple[int, ...],
    ) -> None:
        self.warmup_steps = warmup_steps
        self.cooldown_steps = cooldown_steps
        self.persistence_windows = persistence_windows
        self.plateau_window = plateau_window
        self.plateau_relative_improvement = plateau_relative_improvement
        self.target_metric = target_metric
        self.pressure_threshold = pressure_threshold
        self.branch_widths = branch_widths
        self.next_branch = 0
        self.task_id = -1
        self.losses: list[float] = []
        self.persistence = 0
        self.last_growth_step: int | None = None

    def start_task(self, task_id: int) -> None:
        self.task_id = task_id
        self.losses = []
        self.persistence = 0
        self.last_growth_step = None

    def diagnose(
        self,
        *,
        local_step: int,
        train_metric_ema: float,
        development_loss: float,
        development_metric: float,
        previous_task_retention_pressure: float,
    ) -> TriggerDiagnostic:
        self.losses.append(development_loss)
        plateau = self._plateau()
        underfit = _clip((self.target_metric - development_metric) / max(self.target_metric, 1e-8))
        gap = train_metric_ema - development_metric
        pressure = max(
            _clip(
                0.40 * underfit
                + 0.25 * plateau
                + 0.25 * previous_task_retention_pressure
                + 0.10 * _clip(max(0.0, gap))
            ),
            0.60 * previous_task_retention_pressure,
        )
        current_task_evidence = underfit >= 0.05 and plateau >= 0.35
        memory_evidence = previous_task_retention_pressure >= 0.10
        evidence = bool(
            local_step >= self.warmup_steps
            and (current_task_evidence or memory_evidence)
            and pressure >= self.pressure_threshold
        )
        self.persistence = self.persistence + 1 if evidence else 0
        cooled = self.last_growth_step is None or (
            local_step - self.last_growth_step >= self.cooldown_steps
        )
        grow = bool(
            self.persistence >= self.persistence_windows
            and cooled
            and self.next_branch < len(self.branch_widths)
        )
        return TriggerDiagnostic(
            self.task_id,
            local_step,
            train_metric_ema,
            development_loss,
            development_metric,
            previous_task_retention_pressure,
            gap,
            plateau,
            underfit,
            pressure,
            evidence,
            self.persistence,
            grow,
        )

    def commit_growth(self, local_step: int) -> int:
        if self.next_branch >= len(self.branch_widths):
            raise RuntimeError("no branch capacity remains")
        width = self.branch_widths[self.next_branch]
        self.next_branch += 1
        self.last_growth_step = local_step
        self.persistence = 0
        return width

    def _plateau(self) -> float:
        if len(self.losses) < self.plateau_window:
            return 0.0
        recent = self.losses[-self.plateau_window :]
        improvement = max(0.0, (recent[0] - recent[-1]) / max(recent[0], 1e-8))
        return 1.0 - _clip(improvement / max(self.plateau_relative_improvement, 1e-8))


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))
