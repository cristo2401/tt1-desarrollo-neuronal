import copy
import pytest
import torch
from galaxy35.common import initialize
from galaxy35.training import fit
from galaxy4r1.runtime import Carrier, restore, assert_neutral_episode
from neurodev_galaxy2.twins import module_sha256
from neurodev_galaxy2.durability import load_json
from galaxy4dna.common import seed, settings, utility, initialize_worker
from galaxy4dna.construction import (design, fresh_root, enumerate_actions, reconstruct,
    action_features, program_features, validate_action)
from galaxy4dna.experiment import panels, install_action
from galaxy4dna.learning import Policy, distribution, fit_supervised, from_snapshot, snapshot


@pytest.fixture(autouse=True)
def init():
    initialize_worker('cpu')


@pytest.fixture
def q():
    return {'id':'technical_test_only','split':'technical','layout':'GRID','mechanism':'GRID_EPISODIC','replica':0}


def test_new_disjoint_design():
    groups=[design(s) for s in ('train','diagnostic','evaluation')]
    assert list(map(len,groups))==[24,12,24]
    assert len({q['id'] for g in groups for q in g})==60
    assert len({seed(q['id'],'A_data') for g in groups for q in g})==60
    assert not settings()['old_reserve_open'] and not settings()['galaxy45_executed']


@pytest.mark.parametrize('layout',['SET','SEQUENCE','GRID'])
def test_typed_edit_enumeration(layout,q):
    q={**q,'layout':layout}
    source=fresh_root(q,'Q_source'); menu=enumerate_actions(source)
    assert menu['unique_programs']>10
    assert len(menu['actions'])==1+4*menu['unique_programs']
    assert len({a['id'] for a in menu['actions']})==len(menu['actions'])
    assert len({tuple(action_features(a)) for a in menu['actions']})>20
    for a in menu['actions'][::4]:
        validate_action(source,a)
    assert menu==enumerate_actions(source)


def test_features_exclude_identifiers_and_hashes(q):
    r=fresh_root(q,'Q_source'); other=copy.deepcopy(r)
    other.update(program_sha256='untrusted_not_a_feature',lineage='other',origin='secret')
    assert program_features(r)==program_features(other)
    assert len(program_features(r))==48


def test_honest_reward_separation():
    noop={'A':{'accuracy':.5},'B':{'accuracy':.7}}
    r={'A':{'accuracy':.9},'B':{'accuracy':.6},'failure':None}
    assert utility(r,noop,'B')==pytest.approx(-.1)
    assert utility(r,noop,'BALANCED')==pytest.approx(.15)
    assert utility({'failure':'NaN'},noop,'B')==-1


def test_no_exterior_in_training_panels(q):
    d=panels(q)
    assert set(d)=={'a_train','a_qual','b_train','b_qual'}
    e=panels(q,outer=True)
    assert e['a_eval'].sha256 not in {d['a_train'].sha256,d['a_qual'].sha256}
    assert e['b_eval'].sha256 not in {d['b_train'].sha256,d['b_qual'].sha256}
    assert e['a_eval'].manifest()['teacher_sha256']==d['a_train'].manifest()['teacher_sha256']


def test_neutrality_and_freezing_and_resume(q,tmp_path):
    source=fresh_root(q,'Q_source'); p=fresh_root(q,'P')
    a={'action':'ADD_Q','program':reconstruct(source,None),'edit':None,'site':'POST_BODY','plasticity':'Q_ONLY'}
    parent=Carrier(45001,layout=q['layout']).install('P',p,seed=45002)
    model=install_action(parent,a,q)
    assert [n for n,p in model.named_parameters() if p.requires_grad]
    assert all(n.startswith('slots.Q.') or n=='gates.Q' for n,p in model.named_parameters() if p.requires_grad)
    x=torch.randn(4,8,48)
    assert_neutral_episode(parent,model,(x,x*.5))
    before=module_sha256(parent); d=panels(q)
    cfg={**settings(),'checkpoint_interval':2,'curve_interval':2}
    full=copy.deepcopy(model)
    fit(full,d['b_train'],d['b_qual'],updates=4,seed=99,directory=tmp_path/'full',cfg=cfg)
    fit(model,d['b_train'],d['b_qual'],updates=4,seed=99,directory=tmp_path/'resume',cfg=cfg,pause_after=2)
    restarted=install_action(parent,a,q)
    fit(restarted,d['b_train'],d['b_qual'],updates=4,seed=99,directory=tmp_path/'resume',cfg=cfg)
    assert module_sha256(full)==module_sha256(restarted)
    restored,_=restore(tmp_path/'resume/checkpoint.json')
    assert module_sha256(restored)==module_sha256(full)
    assert module_sha256(parent)==before
    assert float(full.gates['Q'].detach())!=0
    for n,t in parent.state_dict().items():
        if n.startswith(('head.','slots.P.')) or n=='gates.P':
            assert torch.equal(t,full.state_dict()[n])


def test_policy_mixture_probability_and_gradients():
    model=Policy(3,2,19); model.freeze_prior()
    a=torch.randn(7,3); c=torch.randn(7,2)
    p=distribution(model,a,c)
    assert float(p.sum().detach())==pytest.approx(1.) and float(p.min().detach())>=.2/7-1e-7
    loss=-p[3].log(); loss.backward()
    assert all(p.grad is None for p in model.prior.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.residual.parameters())
    restored=from_snapshot(snapshot(model))
    assert torch.equal(model(a,c),restored(a,c))


def test_supervised_checkpoint_resume(tmp_path):
    rows=[{'action_features':[i/10,1.,0.], 'context':[.1,.2], 'utility':i/100} for i in range(10)]
    identity={'rows':'technical','seed':73}
    a=Policy(3,2,73); a.freeze_prior()
    b=copy.deepcopy(a)
    fit_supervised(a,rows,tmp_path/'full/checkpoint.json',steps=50,identity=identity)
    fit_supervised(b,rows,tmp_path/'part/checkpoint.json',steps=25,identity=identity)
    b=Policy(3,2,73); b.freeze_prior()
    fit_supervised(b,rows,tmp_path/'part/checkpoint.json',steps=50,identity=identity)
    assert module_sha256(a)==module_sha256(b)


def test_end_to_end_arm_and_cache(q,tmp_path,monkeypatch):
    import galaxy4dna.experiment as e
    monkeypatch.setattr(e,'ART',tmp_path)
    p=e.parent_job(q)
    assert p['qualified']
    menu=p['menu']['actions']
    a=next(a for a in menu if a['action']=='ADD_Q' and a['edit'] is None and a['plasticity']=='Q_ONLY')
    r=e.arm_job((q,a,None))
    assert not r['failure'] and r['updates']==256
    assert r==e.arm_job((q,a,None))
    assert len(list((tmp_path/'arms').glob('*/*/result.json')))==1


def test_real_reward_learning_resume(q,tmp_path,monkeypatch):
    import galaxy4dna.experiment as e
    import galaxy4dna.learning as l
    monkeypatch.setattr(e,'ART',tmp_path)
    monkeypatch.setattr(l,'ART',tmp_path)
    monkeypatch.setattr(l,'settings',lambda:{**settings(),'policy_steps':2,'rl_episodes':2,'rl_batch':1})
    p=e.parent_job(q); menu=p['menu']['actions']
    e.arm_job((q,menu[0],None)); e.arm_job((q,menu[1],None))
    rows=l.fit_initial([p],{q['id']:{'indices':[1]}},'B',4501,'cpu',lambda:None)
    class Pool:
        def map(self,fn,jobs):return list(map(fn,jobs))
    checks=[0]
    def pause():
        checks[0]+=1
        if checks[0]==2:raise TimeoutError('technical interruption')
    with pytest.raises(TimeoutError):
        l.fit_reward([p],rows,'B',4501,'cpu',Pool(),pause)
    l.fit_reward([p],rows,'B',4501,'cpu',Pool(),lambda:None)
    from neurodev_galaxy2.durability import load_checkpoint
    saved=load_checkpoint(l.model_path('B',4501,'RL'),device=torch.device('cpu'))
    assert saved['episodes']==2 and len(saved['history'])==2
    before=module_sha256(l.load_policy('B',4501,'RL'))
    l.fit_reward([p],rows,'B',4501,'cpu',Pool(),lambda:None)
    assert module_sha256(l.load_policy('B',4501,'RL'))==before
    prior=l.load_policy('B',4501,'SUP').prior.state_dict()
    assert all(torch.equal(v,l.load_policy('B',4501,'RL').prior.state_dict()[k]) for k,v in prior.items())
    assert len(load_checkpoint(l.model_path('B',4501,'SUP_EQUAL'),device=torch.device('cpu'))['identity']['rows'])==64


def test_illegal_edit_rejected(q):
    source=fresh_root(q,'Q_source')
    with pytest.raises(ValueError):
        reconstruct(source,{'family':'DELETE','index':999,'gene':None})


def test_reinforce_uses_actual_mixture_gradient():
    logits=torch.tensor([.1,-.5,.7],requires_grad=True)
    reward=torch.tensor([-1.,.3,.9])
    p=.8*torch.softmax(logits,0)+.2/3
    exact=torch.autograd.grad((p*reward).sum(),logits,retain_graph=True)[0]
    estimator=(p.detach()*(reward-.2)*p.log()).sum()
    observed=torch.autograd.grad(estimator,logits)[0]
    assert torch.allclose(exact,observed,atol=1e-7)
