"""Coordinación entrenable de diagnóstico, regulación, decisión y homeostasis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import torch

from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.controllers.development_heuristic import (
    HeuristicControllerConfig,
    HeuristicDevelopmentController,
)
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.homeostasis.safety_kernel import IndividualSafetyKernel
from neurodev_phase3.homeostasis.scores import GrowthWeights, PruneWeights
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.diagnostics import DiagnosticSnapshot
from neurodev_phase3.organism.lifecycle import LifecycleRegistry
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator, RegulatorConfig
from neurodev_phase3.regulation.controls import LearningControls, RegulatorObservation


@dataclass(slots=True)
class LifetimeState:
    lifecycle: LifecycleRegistry
    homeostasis: HomeostasisManager
    controller: HeuristicDevelopmentController
    regulator: AdaptiveRuleRegulator
    replay: ReplayBuffer
    safety: IndividualSafetyKernel = field(default_factory=IndividualSafetyKernel)
    global_step: int = 0
    task_id: str | None = None
    latest_diagnostics: DiagnosticSnapshot | None = None
    decision_history: list[dict[str, Any]] = field(default_factory=list)

    def state_dict(self) -> dict[str, Any]:
        return {
            "lifecycle": self.lifecycle.state_dict(),
            "homeostasis": {
                "constraints": asdict(self.homeostasis.constraints),
                "growth_weights": asdict(self.homeostasis.growth_weights),
                "prune_weights": asdict(self.homeostasis.prune_weights),
                "state": asdict(self.homeostasis.state),
                "persistence_counts": dict(self.homeostasis.persistence.counts),
                "growth_latch_active": self.homeostasis.growth_latch.active,
            },
            "controller": {
                "config": asdict(self.controller.config),
                "state": self.controller.state_dict(),
            },
            "regulator": {
                "config": asdict(self.regulator.config),
                "state": self.regulator.state_dict(),
            },
            "replay": self.replay.state_dict(),
            "safety": asdict(self.safety),
            "global_step": self.global_step,
            "task_id": self.task_id,
            "latest_diagnostics": (
                self.latest_diagnostics.to_dict() if self.latest_diagnostics is not None else None
            ),
            "decision_history": self.decision_history,
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> LifetimeState:
        lifecycle = LifecycleRegistry.from_state_dict(payload["lifecycle"])
        homeostatic_payload = payload["homeostasis"]
        homeostasis = HomeostasisManager(
            constraints=HomeostasisConstraints(**homeostatic_payload.get("constraints", {})),
            growth_weights=GrowthWeights(**homeostatic_payload.get("growth_weights", {})),
            prune_weights=PruneWeights(**homeostatic_payload.get("prune_weights", {})),
        )
        for key, value in homeostatic_payload["state"].items():
            setattr(homeostasis.state, key, value)
        homeostasis.persistence.counts = dict(homeostatic_payload["persistence_counts"])
        homeostasis.growth_latch.active = bool(homeostatic_payload["growth_latch_active"])
        controller_payload = payload["controller"]
        if "config" in controller_payload:
            raw_controller = dict(controller_payload["config"])
            raw_controller["growth_weights"] = GrowthWeights(**raw_controller["growth_weights"])
            raw_controller["prune_weights"] = PruneWeights(**raw_controller["prune_weights"])
            controller = HeuristicDevelopmentController(HeuristicControllerConfig(**raw_controller))
            controller.load_state_dict(controller_payload["state"])
        else:  # Compatibilidad con checkpoints foundation 0.1.0.
            controller = HeuristicDevelopmentController()
            controller.load_state_dict(controller_payload)
        regulator_payload = payload["regulator"]
        if "config" in regulator_payload:
            regulator = AdaptiveRuleRegulator(RegulatorConfig(**regulator_payload["config"]))
            regulator.load_state_dict(regulator_payload["state"])
        else:
            regulator = AdaptiveRuleRegulator()
            regulator.load_state_dict(regulator_payload)
        diagnostic_payload = payload["latest_diagnostics"]
        safety_payload = payload.get("safety", {})
        return cls(
            lifecycle=lifecycle,
            homeostasis=homeostasis,
            controller=controller,
            regulator=regulator,
            replay=ReplayBuffer.from_state_dict(payload["replay"]),
            safety=IndividualSafetyKernel(**safety_payload),
            global_step=int(payload["global_step"]),
            task_id=payload["task_id"],
            latest_diagnostics=(
                DiagnosticSnapshot.from_dict(diagnostic_payload)
                if diagnostic_payload is not None
                else None
            ),
            decision_history=list(payload["decision_history"]),
        )


class LifetimeOrchestrator:
    def __init__(self, state: LifetimeState) -> None:
        self.state = state

    def diagnostic_cycle(
        self,
        diagnostics: DiagnosticSnapshot,
        *,
        current_width: int | None = None,
        estimated_parameters_after: int | None = None,
        allow_structural_action: bool = True,
    ) -> tuple[DevelopmentDecision, LearningControls]:
        self.state.global_step = diagnostics.global_state.global_step
        self.state.task_id = diagnostics.global_state.task_id
        self.state.latest_diagnostics = diagnostics
        for module_diagnostic in diagnostics.modules:
            module = self.state.lifecycle.modules.get(module_diagnostic.module_id)
            if module is None:
                continue
            module.diagnostic_windows = max(
                module.diagnostic_windows, module_diagnostic.diagnostic_windows
            )
            self.state.lifecycle.mature_if_ready(
                module.module_id,
                diagnostics.global_state.global_step,
                self.state.homeostasis.constraints.minimum_maturity_age,
                self.state.homeostasis.constraints.minimum_diagnostic_windows,
            )
        controls = self.state.regulator.update(_regulator_observation(diagnostics))
        proposed = self.state.controller.decide(diagnostics, self.state.lifecycle)
        selected = self.state.homeostasis.filter(
            proposed,
            diagnostics,
            self.state.lifecycle,
            current_width=current_width,
            estimated_parameters_after=estimated_parameters_after,
        )
        selected = self.state.safety.filter(
            selected,
            self.state.lifecycle,
            current_width=current_width,
            estimated_parameters_after=estimated_parameters_after,
        )
        if not allow_structural_action and selected.selected_action is not DevelopmentAction.NOOP:
            selected = selected.masked("NOT_DEVELOPMENT_BOUNDARY")
        self.state.decision_history.append(selected.to_dict())
        return selected, controls

    def record_logical_execution(self, decision: DevelopmentDecision) -> None:
        if decision.selected_action is DevelopmentAction.MARK_DORMANT:
            self.state.lifecycle.mark_dormant(
                cast(str, decision.target_module_id),
                decision.global_step,
                decision.reason_codes,
            )
        elif decision.selected_action is DevelopmentAction.REACTIVATE:
            self.state.lifecycle.reactivate(
                cast(str, decision.target_module_id),
                decision.global_step,
                decision.reason_codes,
            )
        self.state.homeostasis.record_execution(decision)

    def record_birth(
        self,
        decision: DevelopmentDecision,
        *,
        module_id: str,
        module_type: str,
        birth_mutation_id: str,
        unit_ids: tuple[str, ...],
        parameter_ids: tuple[str, ...],
        runtime_path: str | None = None,
        cohort_indices: tuple[int, ...] = (),
    ) -> None:
        if decision.selected_action not in {
            DevelopmentAction.WIDEN,
            DevelopmentAction.ADD_BLOCK,
        }:
            raise ValueError("only committed growth can create a module")
        self.state.lifecycle.birth(
            module_id=module_id,
            module_type=module_type,
            parent_module_ids=(decision.target_module_id,) if decision.target_module_id else (),
            birth_mutation_id=birth_mutation_id,
            birth_step=decision.global_step,
            unit_ids=unit_ids,
            parameter_ids=parameter_ids,
            runtime_path=runtime_path,
            cohort_indices=cohort_indices,
            reason_codes=decision.reason_codes,
        )
        self.state.homeostasis.record_execution(decision)

    def record_compaction(self, decision: DevelopmentDecision, committed: bool) -> None:
        if decision.selected_action is not DevelopmentAction.PRUNE_COMPACT:
            raise ValueError("record_compaction requires a PRUNE_COMPACT decision")
        if committed:
            self.state.lifecycle.mark_dead(
                cast(str, decision.target_module_id),
                decision.global_step,
                decision.reason_codes,
            )
            self.state.homeostasis.record_execution(decision)
        else:
            self.state.homeostasis.record_rollback(decision.global_step)


def save_lifetime_checkpoint(path: Path, state: LifetimeState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state.state_dict(), temporary)
    temporary.replace(path)


def load_lifetime_checkpoint(path: Path) -> LifetimeState:
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=True))
    return LifetimeState.from_state_dict(payload)


def _regulator_observation(snapshot: DiagnosticSnapshot) -> RegulatorObservation:
    state = snapshot.global_state
    return RegulatorObservation(
        train_loss=state.train_loss,
        validation_loss=state.validation_loss,
        plateau=state.plateau,
        gradient_instability=max(
            (module.gradient.gradient_to_weight_ratio for module in snapshot.modules),
            default=0.0,
        ),
        forgetting=state.forgetting,
        interference=state.interference,
        novelty=state.novelty,
        recent_mutation=float(bool(state.recent_actions)),
    )
