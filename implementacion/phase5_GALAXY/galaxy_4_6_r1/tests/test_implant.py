import copy
import pytest
import torch
from galaxy35.training import fit
from galaxy4r1.runtime import restore, assert_neutral_episode
from galaxy4r1.probes import memory_probe
from galaxy46.diagnostics import human_witness
from neurodev_galaxy2.twins import module_sha256
from galaxy46r1.common import initialize, settings, design, seed
from galaxy46r1.data import panels, initial, fresh_root
from galaxy46r1.audit_implant import implant, eligibility


@pytest.fixture(autouse=True)
def deterministic():
    initialize()


@pytest.mark.parametrize('layout', ['SET', 'GRID'])
@pytest.mark.parametrize('arm', ['HUMAN_PRE', 'HUMAN_POST', 'STATIC_PRE', 'STATIC_POST'])
def test_neutrality_and_size(layout, arm):
    q = next(q for q in design('technical', 1) if q['layout'] == layout)
    parent = initial(q, fresh_root(q, 'P'))
    child = implant(parent, q, arm)
    x = torch.randn(16, 8, 48, generator=torch.Generator().manual_seed(7))
    assert_neutral_episode(parent, child, (x[:8], x[8:]))
    assert sum(v.numel() for v in child.parameters()) - sum(v.numel() for v in parent.parameters()) == 768
    assert human_witness(q)['cost']['resident_parameters'] == 768


def test_resume_and_parent_integrity(tmp_path):
    q = design('technical', 1)[0]
    parent = initial(q, fresh_root(q, 'P')); before = module_sha256(parent)
    d = panels(q, 64)
    a = implant(parent, q, 'HUMAN_POST'); b = copy.deepcopy(a)
    kwargs = dict(updates=32, seed=seed('technical_batches'), cfg=settings(), horizons=[16, 32])
    fit(a, d['b_train'], d['b_qual'], directory=tmp_path/'full', **kwargs)
    fit(b, d['b_train'], d['b_qual'], directory=tmp_path/'resume', pause_after=16, **kwargs)
    # A new process reconstructs the original model; fit then validates identity
    # and loads the saved model/optimizer/RNG itself.
    b = implant(parent, q, 'HUMAN_POST')
    fit(b, d['b_train'], d['b_qual'], directory=tmp_path/'resume', **kwargs)
    assert module_sha256(a) == module_sha256(b)
    c, _ = restore(tmp_path/'resume'/'checkpoint.json')
    assert module_sha256(c) == module_sha256(a)
    assert module_sha256(parent) == before
    h = module_sha256(c); memory_probe(c, d['b_qual'], slot='Q')
    assert module_sha256(c) == h


def test_data_roles_and_namespace():
    q = design('technical', 1)[0]
    d = panels(q, 512, outer=True)
    assert d['b_train'].manifest() != d['b_qual'].manifest()
    assert d['b_eval'].manifest() != d['b_qual'].manifest()
    assert seed('technical') != seed('implant')


def test_gates_fail_without_gain_and_memory():
    parents = [{'query': q, 'qualified': True} for q in design()]
    rows = []
    for q in design():
        for arm in ('NOOP', 'HUMAN_PRE', 'HUMAN_POST'):
            rows.append({'query': q, 'start': 'PRETRAINED_A', 'train_n': 4096, 'arm': arm,
                'measurements': {'1024': {'b_qual': {'accuracy': .7},
                    'memory_inner_Q': {'second_natural': {'accuracy': .7}, 'second_reset': {'accuracy': .7}}}}})
    flags, _ = eligibility(rows, parents)
    assert not any(v['eligible'] for v in flags.values())
