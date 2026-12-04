import copy
import pytest
import torch
from galaxy4r1.programs import Genome, row_for, verified
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.contracts import SearchStratum
from galaxy50.runtime import Organism, fingerprint, restore
from galaxy52.common import initialize_worker, seed
from galaxy52.data import _paired, panel
from galaxy52.training import measure, forward_episode, fit, transform_state
from galaxy52.statistics import interval
from galaxy52.experiment import choose

def witness(layout='SET'):
    genes = [Gene(GeneKind.SHIFT_Y, 1)] if layout == 'GRID' else []
    genes += [Gene(GeneKind.WRITE_STATE), Gene(GeneKind.ADD_STATE), Gene(GeneKind.LINEAR, 8)]
    return row_for(Genome.legacy(ProgramGenome(Layout(layout), SearchStratum.CROSS_CALL_STATE, tuple(genes))),
                   lineage='TECH_HUMAN_WITNESS_ONLY', origin={})

def model(layout='SET'):
    m = Organism(seed('TECH_MODEL'), layout)
    m.add_task('B', 'A'); m.install('Q1', witness(layout), seed=5)
    m.configure('isolate', 'B', 'Q1')
    return m

@pytest.fixture(autouse=True)
def setup():
    initialize_worker('cuda' if torch.cuda.is_initialized() else 'cpu')

@pytest.mark.parametrize('layout', ['SET','GRID'])
@pytest.mark.parametrize('delay', [1,2,4])
def test_counterfactual_pair_contract(layout, delay):
    p = _paired(dict(id='TECH_DATA',layout=layout), 'test', 64, delay)
    assert torch.equal(p.x[::2,1:], p.x[1::2,1:])
    assert torch.equal(p.y[::2,-1], 1-p.y[1::2,-1])
    assert (p.y[:,:-1] == -1).all()
    assert not p.x[:,1:,:,0].any()
    if layout == 'GRID': assert not p.x[:,0,:,0].mean(1).any()
    else: assert torch.equal(p.x[:,0,:,0].mean(1), (2*p.y[:,-1]-1).float())

@pytest.mark.parametrize('layout', ['SET','GRID'])
def test_data_independent_and_deterministic(layout):
    q = dict(id='TECH_DATA',layout=layout)
    assert panel(q,'B','train').sha256 == panel(q,'B','train').sha256
    assert len({panel(q,'B',r).sha256 for r in ('train','inner','recovery')}) == 3
    with pytest.raises(ValueError): panel(q,'B','outer')

@pytest.mark.parametrize('layout', ['SET','GRID'])
@pytest.mark.parametrize('delay', [1,2,4])
def test_interventions(layout, delay):
    m = model(layout)
    with torch.no_grad(): m.routes['B']['Q1'].fill_(.5)
    p = _paired(dict(id='TECH_INTERVENTION',layout=layout),'inner',64,delay)
    before = fingerprint(m)
    r = measure(m,'B',p,interventions=True)
    assert r['sham_exact'] and r['swap_exact'] and r['reset_exact_chance']
    assert r['donor_target_correct'] == r['intact']['final_correct']
    assert r['swap']['correct']+r['intact']['correct'] == r['intact']['n']
    assert fingerprint(m) == before

def test_neutrality_and_gradient_through_memory():
    m = Organism(6,'SET'); m.add_task('B','A')
    x = _paired(dict(id='TECH_GRAD',layout='SET'),'test',8).x
    before = forward_episode(m,x)
    m.install('Q1',witness(),seed=5)
    assert torch.equal(before,forward_episode(m,x))
    with torch.no_grad(): m.routes['B']['Q1'].fill_(.5)
    x = x.requires_grad_()
    z = forward_episode(m,x)[:,-1]
    z.square().sum().backward()
    assert x.grad[:,0].abs().sum() > 0

def test_prune_reactivate_exact():
    m = model(); m.add_task('C','A')
    before = fingerprint(m)
    a = m.remove('Q1'); m.reactivate('Q1',a)
    assert fingerprint(m) == before

def test_resume_exact(tmp_path):
    q = dict(id='TECH_RESUME',layout='SET')
    p = _paired(q,'train',32); inner = _paired(q,'inner',16)
    m = model(); a=copy.deepcopy(m); b=copy.deepcopy(m)
    kwargs=dict(updates=12,stream=37,horizons=(4,8))
    r=fit(a,'B',p,inner,directory=tmp_path/'full',**kwargs)
    paused=fit(b,'B',p,inner,directory=tmp_path/'resume',pause=5,**kwargs)
    assert paused['status']=='PAUSED'
    b=copy.deepcopy(m)
    s=fit(b,'B',p,inner,directory=tmp_path/'resume',**kwargs)
    assert fingerprint(a)==fingerprint(b)
    assert r['curves']==s['curves']
    clone,_=restore(tmp_path/'resume/checkpoint.json')
    assert fingerprint(clone)==fingerprint(b)
    original=copy.deepcopy(m)
    assert fit(original,'B',p,inner,directory=tmp_path/'resume',**kwargs)==s
    with pytest.raises(ValueError):
        fit(copy.deepcopy(m),'B',p,inner,directory=tmp_path/'resume',updates=12,stream=99,horizons=(4,8))

def test_statistics_zero_is_zero():
    r=interval([0]*16,1024,tag='TECH')
    assert r['ci95']==[0.,0.] and r['mean']==0.
    with pytest.raises(TypeError): interval([0.1,0.2],1024,tag='TECH')

def test_statistics_known_difference():
    r=interval([512]*16,1024,tag='TECH')
    assert r['ci95']==[.5,.5]

def test_selection_uses_only_inner_score():
    menu=[dict(id='NOOP',program=None),dict(id='a',program={'cost':{'resident_parameters':10}}),
          dict(id='b',program={'cost':{'resident_parameters':20}})]
    results={k:dict(status='COMPLETE',short=s,long=l) for k,s,l in [('NOOP',.5,.5),('a',.9,.6),('b',.7,.99)]}
    r=choose(dict(id='TECH_SELECT'),menu,results)
    assert r['SHORT']=='a' and r['LONG']=='b' and r['SIZE']=='a' and r['NOOP']=='NOOP'

def test_stateless_exact_chance():
    m=Organism(7,'SET'); m.add_task('B','A')
    p=_paired(dict(id='TECH_NOOP',layout='SET'),'inner',64)
    r=measure(m,'B',p,interventions=True)
    assert r['intact']['accuracy']==.5

def test_failed_menu_is_recorded_without_replacing_seed(tmp_path,monkeypatch):
    from galaxy52 import factory
    cfg=factory.settings();cfg.update(bank_size=4,bank_attempts=100)
    monkeypatch.setattr(factory,'ART',tmp_path)
    monkeypatch.setattr(factory,'settings',lambda:dict(cfg))
    monkeypatch.setattr(factory,'descriptor',lambda row:dict(live=False,labels_used=False))
    q=dict(id='TECH_NO_LIVE',layout='SET')
    r=factory.pool(q)
    assert r['failure']=='INSUFFICIENT_LIVE_PROGRAMS'
    assert r['menu']==[dict(id='NOOP',program=None)]
    assert len(r['bank'])==4 and r['missing_planned_candidates']==8
    assert factory.pool(q)==r and r['query']==q

@pytest.mark.parametrize('task',['A','C','O'])
def test_all_panel_interfaces(task):
    p=panel(dict(id='TECH_INTERFACE',layout='SET'),task,'inner')
    assert p.x.shape[-2:]==(8,48)
    assert p.y.shape==p.x.shape[:2]
    assert len(p.sha256)==64

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_parity():
    m=model(); q=dict(id='TECH_CUDA',layout='SET')
    with torch.no_grad(): m.routes['B']['Q1'].fill_(.4)
    x=_paired(q,'test',8).x
    expected=forward_episode(m,x).detach()
    actual=forward_episode(copy.deepcopy(m).cuda(),x.cuda()).detach().cpu()
    assert torch.allclose(expected,actual,atol=2e-6,rtol=2e-5)
