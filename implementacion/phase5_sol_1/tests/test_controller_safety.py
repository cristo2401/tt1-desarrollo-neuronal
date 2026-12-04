from __future__ import annotations

import hashlib
import math

import pytest
import torch
from torch import nn

from neurodev_phase5sol1.controller import (
    DEFAULT_OPTIONS,
    NOOP_ACTION_ID,
    CandidateAction,
    CausalContextualBandit,
    DetachedObservation,
    DiscreteCQLController,
    OptionKind,
    OptionTransition,
    PairedBanditOutcome,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _observation(first: float = 0.25, second: float = -0.5) -> DetachedObservation:
    return DetachedObservation.from_mapping({"gradient_conflict": second, "loss_slope": first})


def _candidates() -> tuple[CandidateAction, CandidateAction]:
    noop = CandidateAction(
        NOOP_ACTION_ID,
        OptionKind.NOOP,
        torch.zeros(2, dtype=torch.float32),
    )
    express = CandidateAction(
        "gene_local_mix",
        OptionKind.EXPRESS,
        torch.tensor([1.0, 0.25]),
    )
    return noop, express


def test_observations_are_detached_and_reject_semantic_ids() -> None:
    raw = torch.tensor(0.4, requires_grad=True)
    observation = DetachedObservation.from_mapping({"loss_slope": raw, "routing_entropy": 0.2})
    assert not observation.vector.requires_grad
    raw.detach().fill_(99.0)
    assert observation.vector.max().item() < 1.0

    with pytest.raises(ValueError, match="forbidden"):
        DetachedObservation.from_mapping({"task_id": 3.0})
    with pytest.raises(ValueError, match="semantic identifiers"):
        DetachedObservation(torch.ones(1), ("family_name",))


def test_bandit_uses_paired_delta_propensity_and_lcb_fallback() -> None:
    observation = _observation()
    noop, express = _candidates()
    bandit = CausalContextualBandit(2, 2, uncertainty_scale=1.0)

    initial = bandit.select(observation, (noop, express))
    assert initial.action_id == NOOP_ACTION_ID
    assert initial.fallback_to_noop

    exploratory = bandit.select(
        observation,
        (noop, express),
        exploratory=True,
        generator=torch.Generator().manual_seed(42),
    )
    assert 0.0 < exploratory.propensity <= 1.0
    assert sum(exploratory.policy_probabilities.values()) == pytest.approx(1.0)

    for index in range(32):
        outcome = PairedBanditOutcome(
            observation=observation,
            candidate=express,
            candidate_return=11.0,
            noop_return=10.0,
            behavior_propensity=0.5,
            pair_hash=_digest(f"pair-{index}"),
        )
        audit = bandit.update(outcome)
        assert audit.causal_delta == pytest.approx(1.0)
        assert audit.importance_weight == pytest.approx(2.0)

    deployed = bandit.select(observation, (noop, express))
    assert deployed.action_id == express.action_id
    assert not deployed.fallback_to_noop
    assert bandit.update_count == 32


def test_bandit_is_invariant_to_common_return_offset() -> None:
    observation = _observation()
    _, express = _candidates()
    first = CausalContextualBandit(2, 2)
    second = CausalContextualBandit(2, 2)
    first.update(
        PairedBanditOutcome(
            observation,
            express,
            candidate_return=1.5,
            noop_return=0.5,
            behavior_propensity=1.0,
            pair_hash=_digest("first"),
        )
    )
    second.update(
        PairedBanditOutcome(
            observation,
            express,
            candidate_return=101.5,
            noop_return=100.5,
            behavior_propensity=1.0,
            pair_hash=_digest("second"),
        )
    )
    torch.testing.assert_close(first.precision, second.precision)
    torch.testing.assert_close(first.response, second.response)
    incompatible = CausalContextualBandit(2, 2, temperature=0.5)
    with pytest.raises(ValueError, match="hyperparameter mismatch"):
        incompatible.load_state_dict(first.state_dict())


def _legal_mask() -> torch.Tensor:
    return torch.ones(len(DEFAULT_OPTIONS), dtype=torch.bool)


def test_cql_requires_safe_observation_schema_and_noop_legality() -> None:
    with pytest.raises(ValueError, match="semantic identifiers"):
        unsafe = DetachedObservation(torch.ones(1), ("dataset_id",))
        OptionTransition(
            unsafe,
            OptionKind.NOOP,
            0.0,
            unsafe,
            False,
            1,
            1.0,
            _legal_mask(),
            _legal_mask(),
            _digest("reward"),
            _digest("constraints"),
            True,
        )

    legal = _legal_mask()
    legal[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = False
    observation = _observation()
    with pytest.raises(ValueError, match="NOOP"):
        OptionTransition(
            observation,
            OptionKind.EXPRESS,
            1.0,
            observation,
            False,
            1,
            0.5,
            legal,
            _legal_mask(),
            _digest("reward"),
            _digest("constraints"),
            True,
        )


def test_cql_has_conservative_loss_and_support_guard() -> None:
    torch.manual_seed(7)
    controller = DiscreteCQLController(
        2,
        hidden_dimension=16,
        ensemble_size=3,
        minimum_action_support=1,
        minimum_observation_support=1,
        ood_tolerance=0.25,
    )
    observation = _observation()
    initial = controller.select(observation, _legal_mask())
    assert initial.option is OptionKind.NOOP
    assert initial.out_of_support

    transitions = [
        OptionTransition(
            observation=_observation(0.2 + 0.01 * index, -0.55 + 0.01 * index),
            action=OptionKind.EXPRESS,
            reward=1.0,
            next_observation=_observation(0.21 + 0.01 * index, -0.54 + 0.01 * index),
            terminal=index % 3 == 0,
            duration=2,
            behavior_propensity=0.5,
            legal_actions=_legal_mask(),
            next_legal_actions=_legal_mask(),
            reward_audit_sha256=_digest(f"reward-{index}"),
            constraint_audit_sha256=_digest(f"constraint-{index}"),
            constraints_feasible=True,
        )
        for index in range(8)
    ]
    optimizer = torch.optim.Adam(controller.q_heads.parameters(), lr=1e-3)
    stats = controller.update_batch(transitions, optimizer)
    assert math.isfinite(stats.loss)
    assert stats.conservative_penalty >= 0.0
    assert int(controller.action_support[DEFAULT_OPTIONS.index(OptionKind.EXPRESS)]) == 8

    # Hace la decision interpretable y prueba el shield independientemente del training.
    with torch.no_grad():
        for head in controller.q_heads:
            for parameter in head.parameters():
                parameter.zero_()
            final = head.network[-1]
            assert isinstance(final, nn.Linear)
            final.bias[DEFAULT_OPTIONS.index(OptionKind.EXPRESS)] = 2.0

    supported = controller.select(_observation(0.25, -0.5), _legal_mask())
    assert supported.option is OptionKind.EXPRESS
    assert not supported.out_of_support
    assert not supported.fallback_to_noop

    out_of_distribution = controller.select(_observation(20.0, -20.0), _legal_mask())
    assert out_of_distribution.option is OptionKind.NOOP
    assert out_of_distribution.out_of_support
    assert out_of_distribution.fallback_to_noop

    incompatible = DiscreteCQLController(
        2,
        hidden_dimension=16,
        ensemble_size=3,
        cql_alpha=0.25,
        minimum_action_support=1,
        minimum_observation_support=1,
        ood_tolerance=0.25,
    )
    with pytest.raises(ValueError, match="hyperparameters mismatch"):
        incompatible.load_state_dict(controller.state_dict())
