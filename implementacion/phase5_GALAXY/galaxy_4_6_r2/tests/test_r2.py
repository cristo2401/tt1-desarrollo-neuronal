import copy
import pytest
import torch
from galaxy35.training import fit
from galaxy4r1.runtime import restore, assert_neutral_episode
from galaxy46.diagnostics import human_witness
from neurodev_galaxy2.durability import load_checkpoint
from neurodev_galaxy2.twins import module_sha256
from galaxy46r2.common import initialize, settings, design, seed
from galaxy46r2.data import initial, fresh_root, panels
from galaxy46r2.spatial import descriptor, indices
from galaxy46r2.behavior import descriptor as old_descriptor
from galaxy46r2.factory import construct, make_action, validate
from galaxy46r2.worker import promotion
from galaxy46r2.audit_controls import Expert
from galaxy46r2.audit_results import contrast


@pytest.fixture(autouse=True)
def deterministic():
    initialize()


def grid():
    return next(q for q in design('technical', 1) if q['layout'] == 'GRID')


def test_new_data_and_namespace():
    from galaxy46r1.common import seed as old_seed
    q = grid(); d = panels(q, 64, outer=True)
    assert len(set(p.sha256 for p in d.values())) == len(d)
    assert seed('x') != old_seed('x')
    assert len(design()) == 64


def test_spatial_descriptor_reproducible_and_human_control_sensitive():
    row = human_witness(grid()); d = descriptor(row)
    assert d == descriptor(row)
    assert d['eligible'] and not d['labels_used']
    assert all(torch.isfinite(torch.tensor(d['initializations'])).flatten())


def test_position_invariant_program_ineligible():
    from neurodev_galaxy2.generation import Gene, GeneKind as K, ProgramGenome
    from neurodev_galaxy2.contracts import SearchStratum as S
    from neurodev_galaxy2.r2_api import Layout
    from galaxy4r1.programs import Genome, row_for
    row = row_for(Genome.legacy(ProgramGenome(Layout.GRID, S.STATELESS, (Gene(K.LINEAR, 8),))), lineage='technical', origin={})
    assert not descriptor(row)['eligible']


@pytest.mark.parametrize('eligible', [0, 3, 20])
def test_archives_unique_and_context_ignores_memory(eligible):
    rows = [{'id': str(i), 'behavior': {'cell': [i%2, i%3, i%2], 'quality': -i},
             'spatial': {'eligible': i < eligible, 'cell': [i%3, i%2, 0], 'quality': -i}} for i in range(20)]
    for name in ('CONTEXT', 'SPATIAL'):
        result = indices(rows, name)
        assert len(set(result)) == 8
    before = indices(rows, 'CONTEXT')
    for a in rows:
        a['behavior']['cell'][0] = 1-a['behavior']['cell'][0]
    assert indices(rows, 'CONTEXT') == before
    assert sum(rows[i]['spatial']['eligible'] for i in indices(rows, 'SPATIAL')[:min(eligible, 6)]) == min(eligible, 6)


def test_promotion_budget_ties_and_random():
    a = list(range(9)); v = [float(i) for i in a]
    r = promotion(a, v, 'technical', 'SPATIAL')
    assert r == promotion(a, v, 'technical', 'SPATIAL')
    assert r['HALVING'] == [8, 7, 6]
    assert r['EXPLORE'][:2] == [8, 7] and len(set(r['EXPLORE'])) == 3
    assert r['exploration_conditional_probability'] == 1/7
    assert 9*256 == 9*128+3*(512-128)


def test_new_action_replay_and_forgery():
    q = grid(); p = {'query': q, 'source': fresh_root(q, 'Q'), 'parent_hash': 'technical'}
    for attempt in range(100):
        try:
            r, t = construct(p, attempt)
            break
        except (ValueError, TypeError):
            continue
    a = make_action(p, r, t); validate(p, a)
    bad = copy.deepcopy(a); bad['trace_r1']['depth'] += 1
    with pytest.raises(ValueError):
        validate(p, bad)


@pytest.mark.parametrize('kind,count', [('ORDERED_MLP', 3098), ('TINY_CNN', 646)])
def test_control_shapes_parameters_and_trainability(kind, count):
    m = Expert(kind, 4); x = torch.randn(5, 8, 48)
    z, s, w = m(x, {}); assert z.shape == (5, 2) and not s and w == 0
    z.square().mean().backward()
    assert sum(p.numel() for p in m.parameters()) == count
    assert all(p.grad is not None for p in m.parameters())


def test_paired_statistics_units():
    r = contrast([.01]*8, ['a']*4+['b']*4, 'technical')
    assert r['mean_pp'] == 1 and r['ci95_pp'] == [1., 1.] and r['blocks'] == 8


def test_exact_resume_three_prefixes(tmp_path):
    q = grid(); parent = initial(q, fresh_root(q, 'P')); h = module_sha256(parent)
    row = human_witness(q)
    def model():
        m = copy.deepcopy(parent); m.install('Q', row, seed=seed('technical_Q')); return m
    d = panels(q, 64); kwargs = dict(updates=48, seed=seed('tape_technical'), cfg=settings(), horizons=[16, 32, 48])
    a = model(); fit(a, d['b_train'], d['b_qual'], directory=tmp_path/'whole', **kwargs)
    for stage in (16, 32, 48):
        b = model(); fit(b, d['b_train'], d['b_qual'], directory=tmp_path/'resumed', pause_after=stage if stage < 48 else None, **kwargs)
        ca = load_checkpoint(tmp_path/'whole'/f'horizon_{stage}.json', device=torch.device('cpu'))
        cb = load_checkpoint(tmp_path/'resumed'/f'horizon_{stage}.json', device=torch.device('cpu'))
        assert ca['horizons'] == cb['horizons']
        assert all(torch.equal(ca['model'][k], cb['model'][k]) for k in ca['model'])
        for k, state in ca['optimizer']['state'].items():
            for field, v in state.items():
                assert torch.equal(v, cb['optimizer']['state'][k][field])
    assert module_sha256(a) == module_sha256(b) and module_sha256(parent) == h


def test_staged_api_and_frozen_features(tmp_path, monkeypatch):
    from galaxy46r2 import experiment, staged, factory, learning
    for mod in (experiment, staged, factory):
        monkeypatch.setattr(mod, 'ART', tmp_path)
    q = grid(); p = experiment.parent_job(q); assert p['qualified']
    a = make_action(p, None, None)
    for h in (128, 256, 512):
        r = staged.stage_job((q, a, h)); assert r['failure'] is None and r['updates'] == h
    assert staged.stage_job((q, a, 128)) == staged.result(q, a, 128)
    x = learning.features(p, a, a, lambda a: staged.result(q, a, 256))
    assert len(x) == 322
    v = learning.scores(p, [a], a, 'RANK', lambda a: staged.result(q, a, 256))
    assert len(v) == 1 and torch.isfinite(torch.tensor(v)).all()
    assert not (experiment.path_for(q, a, 'final')[0]/'result.json').exists()
