from __future__ import annotations

import hashlib

import pytest

from neurodev_phase5sol1.rewards import (
    ConstraintBudget,
    ConstraintObservation,
    FutureBlockReceipt,
    PairedScoreCurve,
    RewardEvidence,
    RewardStream,
    classification_skill,
    compute_audited_reward,
    control_skill,
    evaluate_constraints,
    regression_skill,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _evidence() -> RewardEvidence:
    return RewardEvidence(
        pair_sha256=_digest("causal-pair"),
        prequential_receipt=FutureBlockReceipt(
            _digest("future-block"),
            RewardStream.META_PREQUENTIAL,
            consumed_once=True,
            trained_before_scoring=False,
        ),
        retention_receipt=FutureBlockReceipt(
            _digest("retention-block"),
            RewardStream.META_RETENTION,
            consumed_once=True,
            trained_before_scoring=False,
        ),
        acquisition=PairedScoreCurve(
            steps=(0, 10),
            candidate_scores=(0.4, 0.8),
            noop_scores=(0.5, 0.6),
        ),
        candidate_retention=(0.8, 0.7),
        noop_retention=(0.7, 0.6),
        structural_churn=2,
    )


def test_reward_is_paired_auditable_and_deterministic() -> None:
    first = compute_audited_reward(_evidence())
    second = compute_audited_reward(_evidence())
    assert first.acquisition_auc_delta == pytest.approx(0.05)
    assert first.retention_delta == pytest.approx(0.1)
    assert first.insertion_shock == pytest.approx(0.1)
    assert first.total == pytest.approx(0.055)
    assert first.audit_sha256 == second.audit_sha256


def test_reward_rejects_reused_or_pretrained_future_blocks() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        FutureBlockReceipt(
            _digest("bad"),
            RewardStream.META_PREQUENTIAL,
            consumed_once=False,
            trained_before_scoring=False,
        )
    with pytest.raises(ValueError, match="before scoring"):
        FutureBlockReceipt(
            _digest("bad-2"),
            RewardStream.META_PREQUENTIAL,
            consumed_once=True,
            trained_before_scoring=True,
        )


def test_constraints_are_non_compensable_and_separate_from_reward() -> None:
    reward_before = compute_audited_reward(_evidence())
    report = evaluate_constraints(
        ConstraintBudget(
            max_resident_parameters=100,
            max_training_macs=1_000,
            max_insertion_shock=0.05,
        ),
        ConstraintObservation(
            resident_parameters=101,
            active_parameters=50,
            training_macs=999,
            inference_macs=50,
            vram_bytes=100,
            structural_actions=1,
            insertion_shock=0.1,
            forgetting=0.0,
        ),
    )
    reward_after = compute_audited_reward(_evidence())
    assert not report.feasible
    assert {item.name for item in report.violations} == {
        "resident_parameters",
        "insertion_shock",
    }
    assert reward_before == reward_after


def test_cross_domain_skill_normalizations() -> None:
    assert classification_skill(negative_log_likelihood=0.0, classes=10) == 1.0
    assert regression_skill(mean_squared_error=0.5, target_variance=2.0) == 0.75
    assert control_skill(observed_return=50.0, random_reference=0.0, expert_reference=100.0) == 0.5
