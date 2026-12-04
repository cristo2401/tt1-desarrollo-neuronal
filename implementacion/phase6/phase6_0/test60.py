import copy

import numpy as np
import pytest
from scipy.stats import rankdata

from analysis60 import rank_index, weighted_ranks
from life53 import Learner
from lesions import (branch_margins, capsule, excise, park, random_alternative, read_student, repair_from_capsule,
                     replay_route, validate_excision, wake)
from streams60 import build_public, eligible, four_visits


@pytest.fixture
def learner():
    result = Learner("paired", 2)
    for bit, head in enumerate(result.body.heads):
        head.common = np.arange(8, dtype=float) / (bit + 3)
        head.live = {2: np.full(8, 1. + bit), 7: np.full(8, 3. + bit)}
        head.cold = {11: np.full(8, 5. + bit).tobytes()}
        head.touched = {2: 4, 7: 8, 11: 1}
        head.serial = 12
        head.routes = {0: 2, 1: 7, 2: 2, 3: 11, 4: None}
    return result


@pytest.mark.parametrize("branch", [2, 11])
def test_true_excision_and_exact_reinsertion(learner, branch):
    original = learner.snapshot()
    token = capsule(learner, branch)
    patient = read_student(original)
    excise(patient, branch)
    for head in patient.body.heads:
        assert head.weights(branch) is None and branch not in head.touched and branch not in head.routes.values()
    validate_excision(original, patient.snapshot(), branch)
    detached = read_student(patient.snapshot())
    repair_from_capsule(detached, token)
    assert detached.snapshot() == original == learner.snapshot()
    assert sum(map(len, token.vectors)) == 128


def test_intervention_preserves_unrelated_state_and_rejects_stowaways(learner):
    original = learner.snapshot()
    excise(learner, 2)
    damaged = learner.snapshot()
    with pytest.raises(ValueError):
        read_student({**damaged, "vault": original})
    tampered = copy.deepcopy(damaged)
    tampered["body"][1]["cold"]["2"] = original["body"][0]["cold"]["11"]
    with pytest.raises(ValueError):
        validate_excision(original, tampered, 2)
    tampered = copy.deepcopy(damaged)
    tampered["body"][1]["routes"]["0"] = 11
    with pytest.raises(ValueError):
        validate_excision(original, tampered, 2)


@pytest.mark.parametrize("branch", [2, 7, 11])
def test_dormancy_and_wake_preserve_all_coefficients(learner, branch):
    ids = (2, 7, 11)
    stored = [[h.weights(k).tobytes() for k in ids] for h in learner.body.heads]
    park(learner, branch)
    for head in learner.body.heads:
        assert branch in head.cold and branch not in head.live
    wake(learner, branch)
    for head, expected in zip(learner.body.heads, stored, strict=True):
        assert branch in head.live and branch not in head.cold
        assert len(head.live) == 2 and len(head.cold) == 1
        assert [head.weights(k).tobytes() for k in ids] == expected


def test_replay_selects_a_survivor_only_for_an_unavailable_route(learner):
    x = np.eye(8)
    y = branch_margins(learner, 11, x)
    learner.rows = [(row, target, 0) for row, target in zip(x, y, strict=True)]
    assert replay_route(learner, 0) == 2
    assert replay_route(learner, 0, blocked=2) == 11
    excise(learner, 2)
    before = learner.snapshot()
    assert replay_route(learner, 0) == 11
    assert replay_route(learner, 2) is None
    assert learner.snapshot() == before
    excise(learner, 11)
    assert replay_route(learner, 0) in {None, 7}


def test_random_lesion_uses_another_branch_when_possible(learner):
    head = learner.body.heads[0]
    rng = np.random.default_rng(913)
    assert random_alternative(head, 2, rng) == 7
    assert random_alternative(head, 11, rng) in {2, 7}
    excise(learner, 11)
    excise(learner, 7)
    assert random_alternative(head, 2, rng) is None


def test_independent_balanced_probes_and_curricula():
    data = build_public("principal", 0)
    for task, pair in enumerate(data.probes):
        visits = four_visits(data, "principal", 0, task)
        assert visits[0].task == visits[-1].task == task
        assert len({v.domain for v in visits}) == 3
        a, b = pair
        assert not set(a.ids) & set(b.ids)
        for probe in pair:
            assert np.ptp(np.bincount(probe.y)) == 0
            for visit in visits:
                if visit.domain == task // 2:
                    assert not set(visit.evidence_ids) & set(probe.ids)
        assert eligible(.5 - .4, .1) and not eligible(.099, .1)


def test_cluster_midranks_match_explicit_duplicate_lives():
    x = np.array([1., 1., 3., 2., 1., 4.])
    life = np.array([0, 0, 0, 1, 2, 2])
    draws = np.zeros((1, 24), dtype=int)
    draws[0, :3] = (1, 0, 2)
    w = draws[0, life]
    actual = weighted_ranks(rank_index(x, life), draws)[0]
    np.testing.assert_array_equal(np.repeat(actual, w), rankdata(np.repeat(x, w)))
