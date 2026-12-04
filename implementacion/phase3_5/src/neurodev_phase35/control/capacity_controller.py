"""Controlador preespecificado: evidencia persistente de underfitting antes de crecer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from neurodev_phase35.models.anatomy import ArchitectureSpec


@dataclass(frozen=True, slots=True)
class CapacityControllerConfig:
    warmup_steps: int
    cooldown_steps: int
    persistence_windows: int
    plateau_window: int
    plateau_relative_improvement: float
    underfit_target_accuracy: float
    maximum_generalization_gap: float
    minimum_rank_fraction: float
    growth_pressure_threshold: float
    minimum_post_growth_relative_gain: float
    width_ladder: tuple[int, ...]
    maximum_residual_blocks: int
    hard_parameter_cap: int


@dataclass(frozen=True, slots=True)
class CapacityDiagnostic:
    step: int
    train_loss_ema: float
    train_accuracy_ema: float
    development_loss: float
    development_accuracy: float
    representation_rank: float
    rank_fraction: float
    plateau_score: float
    underfit_score: float
    generalization_gap: float
    pressure: float
    evidence: bool
    persistence: int
    last_growth_relative_gain: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GrowthDecision:
    step: int
    action: str
    current_spec: ArchitectureSpec
    target_spec: ArchitectureSpec | None
    reason_codes: tuple[str, ...]
    diagnostic: CapacityDiagnostic

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "action": self.action,
            "current_spec": self.current_spec.to_dict(),
            "target_spec": self.target_spec.to_dict() if self.target_spec else None,
            "reason_codes": list(self.reason_codes),
            "diagnostic": self.diagnostic.to_dict(),
        }


class CapacityController:
    def __init__(self, config: CapacityControllerConfig) -> None:
        self.config = config
        self.development_losses: list[float] = []
        self.persistence = 0
        self.last_growth_step: int | None = None
        self.last_attempt_step: int | None = None
        self.pending_growth_step: int | None = None
        self.pending_growth_loss: float | None = None
        self.last_growth_relative_gain: float | None = None
        self.growth_credits: list[dict[str, float | int | bool]] = []
        self.decision_count = 0

    def diagnose_and_decide(
        self,
        *,
        step: int,
        train_loss_ema: float,
        train_accuracy_ema: float,
        development_loss: float,
        development_accuracy: float,
        representation_rank: float,
        rank_fraction: float,
        current_spec: ArchitectureSpec,
    ) -> GrowthDecision:
        self.decision_count += 1
        self._update_growth_credit(step, development_loss)
        self.development_losses.append(development_loss)
        plateau = self._plateau_score()
        underfit = _clip(
            (self.config.underfit_target_accuracy - development_accuracy)
            / max(self.config.underfit_target_accuracy, 1e-8)
        )
        gap = max(0.0, train_accuracy_ema - development_accuracy)
        low_gap = 1.0 - _clip(gap / max(self.config.maximum_generalization_gap, 1e-8))
        pressure = _clip(
            0.35 * plateau + 0.30 * underfit + 0.25 * rank_fraction + 0.10 * low_gap
        )
        evidence = bool(
            step >= self.config.warmup_steps
            and plateau >= 0.50
            and underfit >= 0.10
            and gap <= self.config.maximum_generalization_gap
            and rank_fraction >= self.config.minimum_rank_fraction
            and pressure >= self.config.growth_pressure_threshold
        )
        self.persistence = self.persistence + 1 if evidence else 0
        diagnostic = CapacityDiagnostic(
            step=step,
            train_loss_ema=train_loss_ema,
            train_accuracy_ema=train_accuracy_ema,
            development_loss=development_loss,
            development_accuracy=development_accuracy,
            representation_rank=representation_rank,
            rank_fraction=rank_fraction,
            plateau_score=plateau,
            underfit_score=underfit,
            generalization_gap=gap,
            pressure=pressure,
            evidence=evidence,
            persistence=self.persistence,
            last_growth_relative_gain=self.last_growth_relative_gain,
        )
        blocked = self._blocked_reason(step)
        if blocked is not None:
            return GrowthDecision(step, "NOOP", current_spec, None, (blocked,), diagnostic)
        if self.persistence < self.config.persistence_windows:
            reason = "CAPACITY_EVIDENCE_NOT_PERSISTENT" if evidence else "NO_CAPACITY_EVIDENCE"
            return GrowthDecision(step, "NOOP", current_spec, None, (reason,), diagnostic)
        target = self.next_growth_spec(current_spec)
        if target is None:
            return GrowthDecision(
                step, "NOOP", current_spec, None, ("ANATOMY_LIMIT_REACHED",), diagnostic
            )
        if target.parameters > self.config.hard_parameter_cap:
            return GrowthDecision(
                step, "NOOP", current_spec, None, ("PARAMETER_BUDGET_REJECTED",), diagnostic
            )
        action = "WIDEN" if target.width > current_spec.width else "ADD_BLOCK"
        return GrowthDecision(
            step,
            action,
            current_spec,
            target,
            ("PERSISTENT_UNDERCAPACITY", "LOW_GENERALIZATION_GAP", "BUDGET_OK"),
            diagnostic,
        )

    def record_growth(self, step: int, development_loss_before: float) -> None:
        self.last_growth_step = step
        self.last_attempt_step = step
        self.pending_growth_step = step
        self.pending_growth_loss = development_loss_before
        self.persistence = 0

    def record_rejection(self, step: int) -> None:
        self.last_attempt_step = step
        self.persistence = 0

    def next_growth_spec(self, current: ArchitectureSpec) -> ArchitectureSpec | None:
        if current.residual_blocks == 0:
            wider = next(
                (width for width in self.config.width_ladder if width > current.width), None
            )
            if wider is not None:
                return ArchitectureSpec(current.input_features, wider, current.classes, 0)
        if (
            current.width == max(self.config.width_ladder)
            and current.residual_blocks < self.config.maximum_residual_blocks
        ):
            return ArchitectureSpec(
                current.input_features,
                current.width,
                current.classes,
                current.residual_blocks + 1,
            )
        return None

    def state_dict(self) -> dict[str, Any]:
        return {
            "development_losses": self.development_losses,
            "persistence": self.persistence,
            "last_growth_step": self.last_growth_step,
            "last_attempt_step": self.last_attempt_step,
            "pending_growth_step": self.pending_growth_step,
            "pending_growth_loss": self.pending_growth_loss,
            "last_growth_relative_gain": self.last_growth_relative_gain,
            "growth_credits": self.growth_credits,
            "decision_count": self.decision_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.development_losses = [float(item) for item in state["development_losses"]]
        self.persistence = int(state["persistence"])
        self.last_growth_step = (
            int(state["last_growth_step"]) if state["last_growth_step"] is not None else None
        )
        self.last_attempt_step = (
            int(state["last_attempt_step"])
            if state.get("last_attempt_step") is not None
            else None
        )
        self.pending_growth_step = (
            int(state["pending_growth_step"])
            if state.get("pending_growth_step") is not None
            else None
        )
        self.pending_growth_loss = (
            float(state["pending_growth_loss"])
            if state["pending_growth_loss"] is not None
            else None
        )
        self.last_growth_relative_gain = (
            float(state["last_growth_relative_gain"])
            if state["last_growth_relative_gain"] is not None
            else None
        )
        self.growth_credits = [dict(item) for item in state.get("growth_credits", [])]
        self.decision_count = int(state["decision_count"])

    def _blocked_reason(self, step: int) -> str | None:
        if step < self.config.warmup_steps:
            return "WARMUP"
        if self.last_attempt_step is not None and (
            step - self.last_attempt_step < self.config.cooldown_steps
        ):
            return "POST_MUTATION_ATTEMPT_COOLDOWN"
        return None

    def _plateau_score(self) -> float:
        window = self.config.plateau_window
        if len(self.development_losses) < window:
            return 0.0
        recent = self.development_losses[-window:]
        relative_improvement = max(0.0, (recent[0] - recent[-1]) / max(recent[0], 1e-8))
        return 1.0 - _clip(
            relative_improvement / max(self.config.plateau_relative_improvement, 1e-8)
        )

    def _update_growth_credit(self, step: int, development_loss: float) -> None:
        if (
            self.last_growth_step is None
            or self.pending_growth_step is None
            or self.pending_growth_loss is None
        ):
            return
        if step - self.last_growth_step < self.config.cooldown_steps:
            return
        self.last_growth_relative_gain = (
            self.pending_growth_loss - development_loss
        ) / max(self.pending_growth_loss, 1e-8)
        self.growth_credits.append(
            {
                "growth_step": self.pending_growth_step,
                "credit_step": step,
                "relative_development_loss_gain": self.last_growth_relative_gain,
                "useful": (
                    self.last_growth_relative_gain
                    >= self.config.minimum_post_growth_relative_gain
                ),
            }
        )
        self.pending_growth_step = None
        self.pending_growth_loss = None


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))
