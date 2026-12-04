import copy
import pytest
import torch
from neurodev_galaxy2.generation import Gene, GeneKind as K, ProgramGenome
from neurodev_galaxy2.contracts import SearchStratum as S
from neurodev_galaxy2.r2_api import Layout
from galaxy4r1.programs import Genome, row_for
from galaxy46r1.common import initialize, design
from galaxy46r1.data import fresh_root
from galaxy46r1.behavior import descriptor, state_path, functional_indices
from galaxy46r1.factory import construct, make_action, validate
from galaxy46r1.learning import pair_indices, Predictor


@pytest.fixture(autouse=True)
def deterministic():
    initialize()


def row(kinds):
    # Sealed technical fixtures: never imported by scientific workers.
    genes = tuple(Gene(k, 8) if k == K.LINEAR else Gene(k) for k in kinds)
    g = ProgramGenome(Layout.SET, S.CROSS_CALL_STATE, genes)
    return row_for(Genome.legacy(g), lineage='technical', origin={'search_forbidden': True})


@pytest.mark.parametrize('kinds,live', [([K.LINEAR], False), ([K.LINEAR,K.WRITE_STATE], False),
    ([K.LINEAR,K.ADD_STATE], False), ([K.LINEAR,K.ADD_STATE,K.WRITE_STATE], True)])
def test_state_path_and_empirical_effect(kinds, live):
    r = row(kinds); d = descriptor(r)
    assert d['path']['structural_live'] == live
    assert d['live'] == live
    assert d == descriptor(r)


def test_declared_state_not_rewarded():
    d = descriptor(row([K.LINEAR, K.WRITE_STATE]))
    assert d['path']['declared'] == 1 and d['path']['written'] == 1
    assert not d['live'] and d['vector'][5] == 0


def test_replay_and_forgery():
    q = design('technical_factory', 1)[0]
    p = {'query': q, 'source': fresh_root(q, 'Q'), 'parent_hash': 'technical_parent'}
    for attempt in range(40):
        try:
            r, t = construct(p, attempt)
            break
        except (ValueError, TypeError):
            continue
    a = make_action(p, r, t); validate(p, a)
    forged = copy.deepcopy(a); forged['trace_r1']['depth'] += 1
    with pytest.raises(ValueError):
        validate(p, forged)
    forged = copy.deepcopy(a); forged['parent_hash'] = 'another_parent'
    with pytest.raises(ValueError):
        validate(p, forged)


def test_functional_archive_unique_and_both_state_groups():
    rows = [{'id': str(i), 'behavior': {'cell': [i%2, (i//2)%3, 0], 'quality': -i}} for i in range(24)]
    chosen = functional_indices(rows)
    assert len(set(chosen)) == 8
    assert sum(rows[i]['behavior']['cell'][0] for i in chosen) == 4


def test_pair_ranking_never_crosses_contexts_or_ties():
    rows = [{'context': c, 'y': y} for c in ('a', 'b') for y in (0., .01, .2)]
    pairs, signs, weights = pair_indices(rows)
    for (i, j), sign in zip(pairs, signs):
        assert rows[i]['context'] == rows[j]['context']
        assert abs(rows[i]['y']-rows[j]['y']) > .05
        assert sign == (1 if rows[i]['y'] > rows[j]['y'] else -1)
    assert abs(sum(weights)-2) < 1e-8


def test_predictors_same_capacity():
    a, b = Predictor(1), Predictor(1)
    x = torch.randn(7, 322)
    assert torch.equal(a(x), b(x))
    assert a(x).shape == (7,)


def test_end_to_end_technical_probe_and_features(tmp_path, monkeypatch):
    from galaxy46r1 import factory, experiment, learning
    from galaxy46r1.common import put
    for module in (factory, experiment, learning):
        monkeypatch.setattr(module, 'ART', tmp_path)
    put(tmp_path/'implant_eligibility.json', {'families': {'SET': {'site': 'PRE_BODY'}}})
    q = design('technical_end_to_end', 1)[0]
    p = experiment.parent_job(q)
    assert p['qualified']
    for attempt in range(100):
        try:
            r, t = construct(p, attempt)
            b = descriptor(r)
            break
        except (ValueError, TypeError, FloatingPointError):
            continue
    a = make_action(p, r, t); a['behavior'] = b
    noop = make_action(p, None, None)
    rn = experiment.arm_job((q, noop, 'probe', None))
    ra = experiment.arm_job((q, a, 'probe', None))
    assert rn['failure'] is None and ra['failure'] is None
    x = learning.features(p, a, noop)
    assert len(x) == 322 and all(torch.isfinite(torch.tensor(x)))
    assert not (experiment.path_for(q, a, 'final')[0]/'result.json').exists()
    assert experiment.arm_job((q, a, 'probe', None)) == ra
