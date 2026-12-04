"""Política reactiva determinista; sus coeficientes no se aprenden en Phase 3."""

from __future__ import annotations

from dataclasses import dataclass, field

from neurodev_phase3.controllers.actions import (
    CandidateScore,
    DevelopmentAction,
    DevelopmentDecision,
)
from neurodev_phase3.homeostasis.scores import (
    GrowthWeights,
    PruneWeights,
    growth_pressure,
    prune_pressure,
)
from neurodev_phase3.organism.diagnostics import DiagnosticSnapshot, ModuleDiagnostic
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState


@dataclass(frozen=True, slots=True)
class HeuristicControllerConfig:
    growth_threshold: float = 0.65
    prune_threshold: float = 0.65
    reactivation_importance: float = 0.05
    dormant_safe_importance: float = 0.01
    default_widen_units: int = 16
    widen_before_add_block: int = 2
    growth_weights: GrowthWeights = field(default_factory=GrowthWeights)
    prune_weights: PruneWeights = field(default_factory=PruneWeights)


class HeuristicDevelopmentController:
    def __init__(self, config: HeuristicControllerConfig | None = None) -> None:
        self.config = config or HeuristicControllerConfig()
        self.decision_count = 0

    def decide(
        self, diagnostics: DiagnosticSnapshot, lifecycle: LifecycleRegistry
    ) -> DevelopmentDecision:
        self.decision_count += 1
        state = diagnostics.global_state
        dormant = self._modules_in_state(diagnostics, lifecycle, ModuleLifecycleState.DORMANT)
        harmful_absence = sorted(
            (
                CandidateScore(
                    module.module_id,
                    module.interventional_importance,
                    ("ABSENCE_CAUSES_DAMAGE",),
                )
                for module in dormant
                if module.interventional_importance >= self.config.reactivation_importance
            ),
            key=lambda item: (-item.score, item.module_id),
        )
        if harmful_absence:
            return self._decision(
                diagnostics,
                DevelopmentAction.REACTIVATE,
                harmful_absence[0].module_id,
                0,
                tuple(harmful_absence),
                ("DORMANT_MODULE_NEEDED",),
            )

        grow_score = growth_pressure(state, self.config.growth_weights)
        if grow_score >= self.config.growth_threshold and state.overfit < 0.5:
            active_modules = [
                module
                for module in diagnostics.modules
                if module.lifecycle_state
                in {
                    ModuleLifecycleState.IMMATURE.value,
                    ModuleLifecycleState.MATURE.value,
                }
            ]
            ranking = tuple(
                CandidateScore(
                    module.module_id,
                    module.activation.saturation_ratio + module.activation.usage,
                    ("SATURATION", "ACTIVE_USAGE"),
                )
                for module in sorted(
                    active_modules,
                    key=lambda item: (
                        -(item.activation.saturation_ratio + item.activation.usage),
                        item.module_id,
                    ),
                )
            )
            target = ranking[0].module_id if ranking else None
            recent_widens = state.recent_actions.count(DevelopmentAction.WIDEN.value)
            action = (
                DevelopmentAction.ADD_BLOCK
                if recent_widens >= self.config.widen_before_add_block
                else DevelopmentAction.WIDEN
            )
            return self._decision(
                diagnostics,
                action,
                target,
                self.config.default_widen_units if action is DevelopmentAction.WIDEN else 1,
                ranking,
                ("PERSISTENT_CAPACITY_PRESSURE", "NO_OVERFIT"),
            )

        mature = self._modules_in_state(diagnostics, lifecycle, ModuleLifecycleState.MATURE)
        prune_candidates = sorted(
            (
                CandidateScore(
                    module.module_id,
                    prune_pressure(
                        module,
                        state.budget_pressure,
                        self.config.prune_weights,
                    ),
                    ("LOW_USAGE", "REDUNDANT", "LOW_CAUSAL_IMPORTANCE"),
                )
                for module in mature
                if not module.protected
            ),
            key=lambda item: (-item.score, item.module_id),
        )
        if prune_candidates and prune_candidates[0].score >= self.config.prune_threshold:
            return self._decision(
                diagnostics,
                DevelopmentAction.MARK_DORMANT,
                prune_candidates[0].module_id,
                0,
                tuple(prune_candidates),
                ("MULTISIGNAL_PRUNE_PRESSURE",),
            )

        safe_dormant = sorted(
            (
                CandidateScore(
                    module.module_id,
                    -module.interventional_importance,
                    ("DORMANT_ABSENCE_STABLE",),
                )
                for module in dormant
                if module.interventional_importance <= self.config.dormant_safe_importance
            ),
            key=lambda item: (-item.score, item.module_id),
        )
        if safe_dormant:
            return self._decision(
                diagnostics,
                DevelopmentAction.PRUNE_COMPACT,
                safe_dormant[0].module_id,
                0,
                tuple(safe_dormant),
                ("DORMANCY_VALIDATED",),
            )
        return self._decision(
            diagnostics,
            DevelopmentAction.NOOP,
            None,
            0,
            (),
            ("STATE_STABLE",),
        )

    def state_dict(self) -> dict[str, int]:
        return {"decision_count": self.decision_count}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.decision_count = int(state["decision_count"])

    def _decision(
        self,
        diagnostics: DiagnosticSnapshot,
        action: DevelopmentAction,
        target: str | None,
        magnitude: int,
        ranking: tuple[CandidateScore, ...],
        reasons: tuple[str, ...],
    ) -> DevelopmentDecision:
        global_state = diagnostics.global_state
        return DevelopmentDecision(
            decision_id=f"decision-{global_state.global_step:09d}-{self.decision_count:06d}",
            global_step=global_state.global_step,
            task_id=global_state.task_id,
            proposed_action=action,
            selected_action=action,
            target_module_id=target,
            action_magnitude=magnitude,
            candidate_ranking=ranking,
            reason_codes=reasons,
        )

    @staticmethod
    def _modules_in_state(
        diagnostics: DiagnosticSnapshot,
        lifecycle: LifecycleRegistry,
        state: ModuleLifecycleState,
    ) -> list[ModuleDiagnostic]:
        result: list[ModuleDiagnostic] = []
        for module in diagnostics.modules:
            vital = lifecycle.modules.get(module.module_id)
            if vital is not None and ModuleLifecycleState(vital.lifecycle_state) is state:
                result.append(module)
        return result
