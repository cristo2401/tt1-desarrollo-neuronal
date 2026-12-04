from __future__ import annotations

import json

import pytest

from neurodev_phase46.controller import (
    FEATURE_NAMES,
    ActionRidgeModel,
    LearnedUtilityPolicy,
    RandomSafePolicy,
    RewardRecord,
    StructuralAction,
    TransitionRecord,
    context_vector,
)


def _context(first: float, second: float = 0.0) -> tuple[float, ...]:
    return (first, second, *((0.0,) * (len(FEATURE_NAMES) - 2)))


def _training_records() -> list[TransitionRecord]:
    records: list[TransitionRecord] = []
    # NOOP conserva utilidad cero. WIDEN aprende que plateau positivo es util;
    # las otras acciones quedan observadas, pero deliberadamente peores.
    for value in (-2.0, -1.0, 1.0, 2.0):
        context = _context(value)
        records.extend(
            (
                TransitionRecord(context, StructuralAction.NOOP, 0.0),
                TransitionRecord(context, StructuralAction.WIDEN, value),
                TransitionRecord(context, StructuralAction.ADD_BLOCK, -0.5),
                TransitionRecord(context, StructuralAction.PRUNE, -1.0),
            )
        )
    return records


def test_context_vector_uses_canonical_order_and_rejects_missing() -> None:
    features = {name: float(index) for index, name in enumerate(FEATURE_NAMES)}
    assert context_vector(features) == tuple(float(index) for index in range(len(FEATURE_NAMES)))
    features.pop(FEATURE_NAMES[-1])
    with pytest.raises(ValueError, match="missing controller features"):
        context_vector(features)


def test_random_safe_policy_is_reproducible_and_never_uses_invalid_action() -> None:
    weights = {"NOOP": 1.0, "WIDEN": 4.0, "ADD_BLOCK": 8.0, "PRUNE": 16.0}
    left = RandomSafePolicy(4701, weights)
    right = RandomSafePolicy(4701, weights)
    valid = (StructuralAction.NOOP, StructuralAction.WIDEN)
    left_draws = [left.select(_context(0.0), valid) for _ in range(40)]
    right_draws = [right.select(_context(0.0), valid) for _ in range(40)]
    assert left_draws == right_draws
    assert set(left_draws) <= set(valid)
    assert StructuralAction.WIDEN in left_draws
    assert left.action_probabilities(valid) == {
        StructuralAction.NOOP: 0.2,
        StructuralAction.WIDEN: 0.8,
    }
    assert left.last_propensity in (0.2, 0.8)


def test_reward_and_transition_keep_an_auditable_decomposition() -> None:
    reward = RewardRecord(
        opportunity_delta=0.10,
        retention_delta=0.20,
        adaptation_delta=0.30,
        cost_penalty=0.01,
        damage_penalty=0.02,
    )
    expected = 0.10 + 0.35 * 0.20 + 0.20 * 0.30 - 0.01 - 0.02
    assert reward.total == pytest.approx(expected)
    transition = TransitionRecord.from_reward_record(
        _context(0.0), StructuralAction.ADD_BLOCK, reward
    )
    assert transition.reward == pytest.approx(expected)
    assert json.dumps(transition.to_dict())


def test_per_action_ridge_learns_normalized_values_and_roundtrips_json() -> None:
    model = ActionRidgeModel.fit(_training_records(), ridge_alpha=0.01)
    assert model.sample_counts == dict.fromkeys(StructuralAction, 4)
    positive = _context(1.5)
    assert model.predict(positive, StructuralAction.WIDEN) > model.predict(
        positive, StructuralAction.NOOP
    )
    restored = ActionRidgeModel.from_json(model.to_json())
    assert restored.to_dict() == model.to_dict()
    assert restored.predict(positive, StructuralAction.WIDEN) == pytest.approx(
        model.predict(positive, StructuralAction.WIDEN)
    )
    assert model.feature_min == ((-2.0,) + (0.0,) * (len(FEATURE_NAMES) - 1))
    assert model.feature_max == ((2.0,) + (0.0,) * (len(FEATURE_NAMES) - 1))


def test_ridge_supports_clipped_inverse_propensity_weighting() -> None:
    records = [
        TransitionRecord(
            _context(0.0), StructuralAction.WIDEN, 0.0, propensity=1.0
        ),
        TransitionRecord(
            _context(0.0), StructuralAction.WIDEN, 10.0, propensity=0.01
        ),
    ]
    plain = ActionRidgeModel.fit(records, ridge_alpha=0.0)
    weighted = ActionRidgeModel.fit(
        records,
        ridge_alpha=0.0,
        inverse_propensity_weighting=True,
        maximum_importance_weight=4.0,
    )
    assert plain.predict(_context(0.0), StructuralAction.WIDEN) == pytest.approx(5.0)
    assert weighted.predict(_context(0.0), StructuralAction.WIDEN) == pytest.approx(8.0)
    assert weighted.inverse_propensity_weighting is True
    assert weighted.maximum_importance_weight == 4.0
    assert ActionRidgeModel.from_json(weighted.to_json()).to_dict() == weighted.to_dict()


def test_ipw_rejects_a_transition_without_exact_propensity() -> None:
    with pytest.raises(ValueError, match="require propensity"):
        ActionRidgeModel.fit(
            [TransitionRecord(_context(0.0), StructuralAction.NOOP, 0.0)],
            inverse_propensity_weighting=True,
        )
    with pytest.raises(ValueError, match="propensity must be in"):
        TransitionRecord(
            _context(0.0), StructuralAction.NOOP, 0.0, propensity=0.0
        )


def test_learned_policy_requires_margin_and_respects_valid_actions() -> None:
    model = ActionRidgeModel.fit(_training_records(), ridge_alpha=0.01)
    policy = LearnedUtilityPolicy(model, margin=0.25, min_samples_per_action=2)
    valid = (StructuralAction.NOOP, StructuralAction.WIDEN, StructuralAction.ADD_BLOCK)
    assert policy.select(_context(1.5), valid) is StructuralAction.WIDEN
    assert policy.select(_context(-1.5), valid) is StructuralAction.NOOP
    assert policy.select(
        _context(1.5), (StructuralAction.NOOP, StructuralAction.ADD_BLOCK)
    ) is StructuralAction.NOOP


def test_learned_policy_forces_noop_outside_discovery_support() -> None:
    model = ActionRidgeModel.fit(_training_records(), ridge_alpha=0.01)
    policy = LearnedUtilityPolicy(model, margin=0.0, feature_clip_z=4.0)
    valid = (StructuralAction.NOOP, StructuralAction.WIDEN)
    assert policy.select(_context(1.5), valid) is StructuralAction.WIDEN
    assert policy.select(_context(3.0), valid) is StructuralAction.NOOP
    assert policy.ood_count == 1
    assert policy.last_audit_reason == "OOD_FALLBACK_NOOP"

    restored = LearnedUtilityPolicy.from_dict(policy.to_dict())
    assert restored.ood_count == 1
    assert restored.last_audit_reason == "OOD_FALLBACK_NOOP"
    assert restored.feature_clip_z == 4.0


def test_z_clip_is_separate_from_ood_and_legacy_model_has_no_support() -> None:
    records = [
        TransitionRecord(_context(0.0), StructuralAction.WIDEN, 0.0)
        for _ in range(24)
    ]
    records.append(TransitionRecord(_context(100.0), StructuralAction.WIDEN, 100.0))
    model = ActionRidgeModel.fit(records, ridge_alpha=0.01)
    context = _context(100.0)
    assert model.is_out_of_support(context) is False
    unclipped = model.predict(context, StructuralAction.WIDEN)
    clipped = model.predict(context, StructuralAction.WIDEN, feature_clip_z=4.0)
    assert clipped < unclipped

    legacy = model.to_dict()
    legacy.pop("feature_min")
    legacy.pop("feature_max")
    legacy_model = ActionRidgeModel.from_dict(legacy)
    assert legacy_model.feature_min is None
    assert legacy_model.is_out_of_support(_context(1_000_000.0)) is False


def test_policy_observe_records_scalar_and_decomposed_rewards() -> None:
    explorer = RandomSafePolicy(9)
    context = _context(0.0)
    explorer.observe(context, StructuralAction.NOOP, 0.2, propensity=1.0)
    explorer.observe(
        context,
        StructuralAction.PRUNE,
        RewardRecord(0.1, 0.0, 0.0, 0.02, 0.01),
        propensity=0.4,
    )
    assert len(explorer.records) == 2
    assert explorer.records[0].reward == pytest.approx(0.2)
    assert explorer.records[1].reward_terms is not None
    assert explorer.records[0].propensity == 1.0
    assert explorer.records[1].propensity == 0.4
    assert json.dumps(explorer.serialized_records())


def test_random_observation_uses_the_exact_last_propensity() -> None:
    explorer = RandomSafePolicy(17, {"NOOP": 1.0, "WIDEN": 3.0})
    context = _context(0.2)
    action = explorer.select(
        context, (StructuralAction.NOOP, StructuralAction.WIDEN)
    )
    expected = {StructuralAction.NOOP: 0.25, StructuralAction.WIDEN: 0.75}[action]
    explorer.observe(context, action, 0.1)
    assert explorer.records[-1].propensity == expected
