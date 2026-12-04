"""Shadow validation and auditable commit/rollback for GALAXY.0 actions."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import ActionKind, Galaxy0Config, canonical_sha256
from .experiment import TrialResult


@dataclass(frozen=True, slots=True)
class TransactionReceipt:
    selected_action: ActionKind
    deployed_action: ActionKind
    accepted: bool
    rolled_back: bool
    reason: str
    factual_advantage: float
    endpoint_damage: float
    candidate_model_sha256: str
    noop_model_sha256: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "phase5-galaxy0-transaction-v1",
            "selected_action": self.selected_action.value,
            "deployed_action": self.deployed_action.value,
            "accepted": self.accepted,
            "rolled_back": self.rolled_back,
            "reason": self.reason,
            "factual_advantage": self.factual_advantage,
            "endpoint_damage": self.endpoint_damage,
            "candidate_model_sha256": self.candidate_model_sha256,
            "noop_model_sha256": self.noop_model_sha256,
            "receipt_sha256": self.receipt_sha256,
        }


def validate_transaction(
    selected: ActionKind,
    trials: dict[ActionKind, TrialResult],
    config: Galaxy0Config,
) -> TransactionReceipt:
    if ActionKind.NOOP not in trials or selected not in trials:
        raise ValueError("transaction requires paired NOOP and selected trials")
    noop = trials[ActionKind.NOOP]
    candidate = trials[selected]
    advantage = candidate.utility - noop.utility
    damage = max(0.0, noop.endpoint_accuracy - candidate.endpoint_accuracy)
    if selected is ActionKind.NOOP:
        accepted = False
        deployed = ActionKind.NOOP
        reason = "NOOP_SELECTED"
    elif advantage < config.commit_margin:
        accepted = False
        deployed = ActionKind.NOOP
        reason = "UTILITY_MARGIN_REJECT"
    elif damage > config.maximum_endpoint_damage:
        accepted = False
        deployed = ActionKind.NOOP
        reason = "ENDPOINT_DAMAGE_ROLLBACK"
    else:
        accepted = True
        deployed = selected
        reason = "SHADOW_GATE_COMMIT"
    core = {
        "selected_action": selected.value,
        "deployed_action": deployed.value,
        "accepted": accepted,
        "reason": reason,
        "factual_advantage": advantage,
        "endpoint_damage": damage,
        "candidate_model_sha256": candidate.model_sha256,
        "noop_model_sha256": noop.model_sha256,
    }
    return TransactionReceipt(
        selected_action=selected,
        deployed_action=deployed,
        accepted=accepted,
        rolled_back=selected is not ActionKind.NOOP and not accepted,
        reason=reason,
        factual_advantage=advantage,
        endpoint_damage=damage,
        candidate_model_sha256=candidate.model_sha256,
        noop_model_sha256=noop.model_sha256,
        receipt_sha256=canonical_sha256(core),
    )
