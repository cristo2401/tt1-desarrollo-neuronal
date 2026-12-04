"""Espacio cerrado de acciones y decisión explicable."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any


class DevelopmentAction(StrEnum):
    NOOP = "NOOP"
    WIDEN = "WIDEN"
    ADD_BLOCK = "ADD_BLOCK"
    MARK_DORMANT = "MARK_DORMANT"
    REACTIVATE = "REACTIVATE"
    PRUNE_COMPACT = "PRUNE_COMPACT"


@dataclass(frozen=True, slots=True)
class CandidateScore:
    module_id: str
    score: float
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DevelopmentDecision:
    decision_id: str
    global_step: int
    task_id: str | None
    proposed_action: DevelopmentAction
    selected_action: DevelopmentAction
    target_module_id: str | None
    action_magnitude: int
    candidate_ranking: tuple[CandidateScore, ...]
    reason_codes: tuple[str, ...]
    masked_actions: tuple[DevelopmentAction, ...] = ()
    homeostasis_reason: str | None = None
    safety_reason: str | None = None

    def masked(self, reason: str, action: DevelopmentAction | None = None) -> DevelopmentDecision:
        masked_action = action or self.proposed_action
        return replace(
            self,
            selected_action=DevelopmentAction.NOOP,
            masked_actions=tuple(dict.fromkeys((*self.masked_actions, masked_action))),
            homeostasis_reason=reason,
        )

    def with_magnitude(self, magnitude: int, reason: str) -> DevelopmentDecision:
        return replace(
            self,
            action_magnitude=magnitude,
            reason_codes=(*self.reason_codes, reason),
        )

    def safety_masked(self, reason: str) -> DevelopmentDecision:
        return replace(
            self,
            selected_action=DevelopmentAction.NOOP,
            masked_actions=tuple(dict.fromkeys((*self.masked_actions, self.selected_action))),
            safety_reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "global_step": self.global_step,
            "task_id": self.task_id,
            "proposed_action": self.proposed_action.value,
            "selected_action": self.selected_action.value,
            "target_module_id": self.target_module_id,
            "action_magnitude": self.action_magnitude,
            "candidate_ranking": tuple(
                {
                    "module_id": candidate.module_id,
                    "score": candidate.score,
                    "reason_codes": candidate.reason_codes,
                }
                for candidate in self.candidate_ranking
            ),
            "reason_codes": self.reason_codes,
            "masked_actions": tuple(action.value for action in self.masked_actions),
            "homeostasis_reason": self.homeostasis_reason,
            "safety_reason": self.safety_reason,
        }
