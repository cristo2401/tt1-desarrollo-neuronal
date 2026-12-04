import copy
import numpy as np
import pytest
import torch
from galaxy46.common import initialize_worker,seed,design,settings
from galaxy46.construction import fresh_root,encode,validate,make_action
from galaxy46.diagnostics import Expert,human_witness
from galaxy4r1.programs import Genome,mutate,row_for,check
from galaxy4r1.runtime import Carrier,restore,assert_neutral_episode
from galaxy35.training import fit
from galaxy46.experiment import panels
from neurodev_galaxy2.twins import module_sha256
from neurodev_galaxy2.arena import _target,_episodic_target

@pytest.fixture(autouse=True)
def setup():initialize_worker('cpu')

def query(layout='GRID',mechanism='GRID_MULTISCALE'):
    return {'id':'TECHNICAL_G46_'+mechanism,'layout':layout,'mechanism':mechanism,'split':'technical'}

def test_design_disjoint():
    groups=[{q['id'] for q in design(s)} for s in settings()['blocks']]
    assert sum(map(len,groups))==len(set.union(*groups))
    for s,n in settings()['blocks'].items():assert len(design(s))==n

@pytest.mark.parametrize('layout',['SET','SEQUENCE','GRID'])
def test_root_and_exact_mutation_replay(layout):
    q=query(layout);root=fresh_root(q,'Q');parent={'query':q,'source':root,'parent_hash':'technical'}
    for i in range(30):
        s=seed('technicalmut',layout,i);rng=torch.Generator().manual_seed(s);g=Genome.from_dict(root['builder']);tr=[]
        try:
            for _ in range(2):g,t=mutate(g,rng,'G1','M1');tr.append(t)
            row=row_for(g,lineage='technical',origin={});check(row)
        except (ValueError,TypeError):continue
        a=make_action(parent,row,{'seed':s,'mutations':tr});validate(parent,a)
        assert len(encode(row))==80
        a['parent_hash']='stale'
        with pytest.raises(ValueError):validate(parent,a)
        return
    pytest.fail('no valid technical mutation')

def test_inner_encoding_not_collapsed():
    q=query('SET','SET_COMPOSITION');a=human_witness(q);b=copy.deepcopy(a);b['builder']['edges'][0]=['RELU']
    assert encode(a)!=encode(b)

@pytest.mark.parametrize('layout,mechanism',[('SET','SET_EPISODIC'),('SEQUENCE','SEQUENCE_EPISODIC'),('GRID','GRID_EPISODIC')])
def test_neutral_private_state(layout,mechanism):
    q=query(layout,mechanism);p=Carrier(71,layout=layout).install('P',fresh_root(q,'P'),seed=72)
    m=copy.deepcopy(p).install('Q',human_witness(q),seed=73)
    x=torch.randn(4,8,48);assert_neutral_episode(p,m,(x,x))
    assert module_sha256(p)!=module_sha256(m)

def test_resume_exact(tmp_path):
    q=query('SET','SET_COMPOSITION');d=panels(q);m=Carrier(78,layout='SET');initial=copy.deepcopy(m)
    cfg={**settings(),'checkpoint_interval':2,'curve_interval':4}
    a=fit(m,d['b_train'],d['b_qual'],updates=8,seed=91,directory=tmp_path/'one',cfg=cfg,horizons=[4,8])
    fit(initial,d['b_train'],d['b_qual'],updates=8,seed=91,directory=tmp_path/'two',cfg=cfg,horizons=[4,8],pause_after=4)
    resumed=Carrier(78,layout='SET')
    b=fit(resumed,d['b_train'],d['b_qual'],updates=8,seed=91,directory=tmp_path/'two',cfg=cfg,horizons=[4,8])
    assert module_sha256(m)==module_sha256(resumed)
    assert a['curve']==b['curve']

def test_mean_control_cannot_distinguish_left_right():
    x=torch.zeros(2,8,48);g=x.reshape(2,2,4,48)
    g[:,:,:2,:2]=1;g[:,:,2:,:2]=-1
    flipped=g.flip(2).reshape_as(x)
    assert _target(__import__('neurodev_galaxy2.arena',fromlist=['Mechanism']).Mechanism.GRID_MULTISCALE,x[0]) != _target(__import__('neurodev_galaxy2.arena',fromlist=['Mechanism']).Mechanism.GRID_MULTISCALE,flipped[0])
    m=Expert('MEAN','GRID',0)
    assert torch.equal(m(x)[0],m(flipped)[0])
    ordered=Expert('ORDERED','GRID',0)
    assert not torch.equal(ordered(x)[0],ordered(flipped)[0])

@pytest.mark.parametrize('q',[query(l,m) for l,ms in settings()['pilot_mechanisms'].items() for m in ms])
def test_targets_and_episode_reset(q):
    d=panels(q)['b_train'];x,y,resets=d.tensors()
    if d.mechanism.episodic:
        assert resets[::2].all() and not resets[1::2].any()
        expected=[_episodic_target(d.mechanism,x[i-i%2],x[i-i%2+1],second_call=bool(i%2)) for i in range(len(x))]
    else:expected=[_target(d.mechanism,z) for z in x]
    assert torch.equal(y,torch.tensor(expected))

def test_mini_pipeline_and_feature_masks(tmp_path,monkeypatch):
    from galaxy46 import construction as c,experiment as e
    for module in (c,e):monkeypatch.setattr(module,'ART',tmp_path)
    q=query('SET','SET_COMPOSITION');p=e.parent_job(q)
    assert p['qualified']
    b=c.pool(p)
    assert len(b['LOCAL'])==len(b['DIVERSE'])==8
    for a in b['DIVERSE']:c.validate(p,a)
    no=e.arm_job((q,b['NOOP'],'probe',256,None));a=b['DIVERSE'][0]
    r=e.arm_job((q,a,'probe',256,None))
    assert not r['failure']
    enc={kind:c.features(p,a,r,no,kind) for kind in ('BLIND','SNAPSHOT','CURVE','FUNCTIONAL')}
    assert all(len(v)==308 for v in enc.values())
    assert enc['BLIND'][268:]==[0.]*40
    assert enc['SNAPSHOT'][280:]==[0.]*28
    assert enc['CURVE'][-4:]==[0.]*4
    assert enc['FUNCTIONAL'][-4:]==r['functional']
    assert e.arm_job((q,a,'probe',256,None))==r
