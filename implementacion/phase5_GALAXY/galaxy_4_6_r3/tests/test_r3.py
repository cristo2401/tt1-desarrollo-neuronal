import copy
import numpy as np
import pytest
import torch
from neurodev_galaxy2.durability import load_checkpoint
from galaxy46r3 import common, data, factory, features, learning, selection

@pytest.fixture(autouse=True)
def deterministic(): common.initialize()

def synthetic():
    rng = np.random.default_rng(12)
    return [{'x': rng.normal(size=333).tolist(), 'y': float(i%9)/10, 'residual': float(i%5)/10,
             'probe': .5, 'family': i//18, 'context': str(i//9), 'action': str(i)} for i in range(36)]

def test_design_disjoint_and_counts():
    sets = [set(q['id'] for q in common.design(s)) for s in ('train','calibration','evaluation')]
    assert list(map(len, sets)) == [128,64,96]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])

def test_partition_stable_and_unique():
    ss = [factory.partition(common.digest(i)) for i in range(1000)]
    assert set(ss) == {'train','calibration','evaluation'}
    assert factory.partition('x') == factory.partition('x')

def test_graph_group_ignores_attributes(monkeypatch):
    class P:
        def __init__(self, p): self.p = p
        def to_dict(self): return self.p
    class V:
        def __init__(self, p): self.physical_program=P(p)
    monkeypatch.setattr(factory,'verified',lambda row: V(row))
    p={'layout':'GRID','nodes':[{'op':'SHIFT','inputs':['n0'],'attrs':{'dx':1}}],'output':'n1'}
    q=copy.deepcopy(p);q['nodes'][0]['attrs']['dx']=-2
    assert factory.structural_group(p)==factory.structural_group(q)
    q['nodes'][0]['op']='TANH'
    assert factory.structural_group(p)!=factory.structural_group(q)

def test_features_only_load_probes_and_no_outer(monkeypatch):
    phases=[]
    monkeypatch.setattr(features,'result',lambda q,a,p: phases.append(p) or {})
    def old(p,a,n,loader): loader(a);loader(n);return [0.]*322
    monkeypatch.setattr(features,'old_features',old)
    monkeypatch.setattr(features,'value',lambda q,a,p: phases.append(p) or .5)
    aa=[{'program':None}]*9
    x=features.matrix({'query':{'layout':'SET'}},aa,True)
    assert x.shape==(9,333) and set(phases)=={'probe'}
    assert np.all(x[:,-1]==.5)

@pytest.mark.parametrize('kind',['MSE','RANK','RESIDUAL'])
def test_exact_model_resume(kind,tmp_path):
    rows=synthetic()
    learning.neural_fit(rows,kind,1,'cpu',steps=26,directory=tmp_path/'full')
    learning.neural_fit(rows,kind,1,'cpu',steps=26,directory=tmp_path/'resume',pause=13)
    learning.neural_fit(rows,kind,1,'cpu',steps=26,directory=tmp_path/'resume')
    a=load_checkpoint(tmp_path/'full/checkpoint.json',device=torch.device('cpu'))
    b=load_checkpoint(tmp_path/'resume/checkpoint.json',device=torch.device('cpu'))
    assert a['step']==b['step']==26
    assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model'])
    changed=copy.deepcopy(rows);changed[0]['y']+=1
    with pytest.raises(ValueError): learning.neural_fit(changed,kind,1,'cpu',steps=26,directory=tmp_path/'full')

def test_training_rejects_calibration():
    with pytest.raises(ValueError): learning.training_rows([{'query':{'split':'calibration'}}])

def test_safe_abstains_and_accepts():
    assert selection.choose_safe(np.ones((3,9)),0)[0]==0
    e=np.zeros((3,9));e[:,2]=.02
    assert selection.choose_safe(e,0)[0]==2
    e[:,2]=[.00,.01,.08]
    assert selection.choose_safe(e,0)[0]==0

def test_ridge_finite_and_idempotent(tmp_path,monkeypatch):
    monkeypatch.setattr(learning,'ART',tmp_path)
    a=learning.ridge_fit(synthetic(),1);b=learning.ridge_fit(synthetic(),1)
    assert a==b and a['parameters']==188

def test_calibration_falls_back_without_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(selection,'ART',tmp_path)
    ps=[{'query':{'id':f'{f}{i}','layout':f,'split':'calibration'}} for f in ('SET','GRID') for i in range(32)]
    rows=[{'context':p['query']['id'],'method':m,'action':{}} for p in ps for m in selection.OPTIONS]
    common.put(tmp_path/'decisions_calibration.json',{'rows':rows})
    monkeypatch.setattr(selection,'value',lambda *args: .5)
    rule=selection.calibrate(ps)
    assert rule['chosen']=={'SET':'SHORT','GRID':'SHORT'} and not rule['evaluation_seen']

def test_full_sandbox_factory_and_model_resume():
    from galaxy46r3.technical import sandbox_smoke
    r=sandbox_smoke()
    assert r['passed'] and r['bank']==512 and not r['scientific_data_used']
