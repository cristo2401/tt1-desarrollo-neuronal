from dataclasses import asdict
import numpy as np
import pytest
import torch

from organism import Action,Organism,fit_visit
from policy_r8 import collect_twins,limited_menu,public_features
from streams import BUDGETS,CAL_IDS,EVAL_IDS,FIT_IDS,RULES
from streams import compose,encounters,panels,rng,stream_hash,task_plan
from trajectory import follow,recovery_twins,score_trajectory


def mock_bank():
    return {layout:np.stack((-np.ones(160),np.ones(160)))*val for layout,val in (("G",.95),("S",.97))}


def stream_and_banks():
    banks={r:mock_bank() for r in ("support","current","current_extra")}
    return encounters("TECH",1,"TRAIN",banks),banks


def test_splits_are_independent_and_balanced():
    assert len(set(FIT_IDS+CAL_IDS+EVAL_IDS))==36
    groups=[]
    for bank in RULES.values():
        assert (bank.sum(1)==4).all()
        groups.append({tuple(y) for a in bank for y in (a,1-a)})
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    seq,specs,rules=task_plan("TECH",1,"TRAIN")
    assert len(seq)==12 and len(set(seq))==6 and len(set(rules.values()))==4
    first=list(dict.fromkeys(seq))
    shared=[(a,b) for i,a in enumerate(first) for b in first[i+1:] if rules[a]==rules[b]]
    assert len(shared)==2 and all({specs[a][0],specs[b][0]}=={"S","G"} for a,b in shared)


def test_features_depend_only_on_observation():
    bank=mock_bank()
    r=RULES["TRAIN"][0]
    x,y=compose(bank,("M",r),64,rng("input"))
    u,v=compose(bank,("M",1-r),64,rng("input"))
    np.testing.assert_array_equal(x,u)
    np.testing.assert_array_equal(y,-v)
    assert len(np.unique(x,axis=0))==8
    np.testing.assert_allclose(x[:,7],x[:,1]*x[:,2]*x[:,3])


def test_reservoir_contains_only_presented_experience():
    st,_=stream_and_banks()
    history=set()
    for e in st:
        mx,my,mt=e.memory
        assert len(my)<=48
        for x,y,t in zip(mx,my,mt,strict=True):
            assert (t,tuple(x),y) in history
        for x,y in zip(e.current_x.reshape(-1,8),e.current_y.flatten(),strict=True):
            history.add((e.task,tuple(x),y))
    assert stream_hash(st)==stream_hash(stream_and_banks()[0])


def test_hot_cold_neutrality_removal_and_roundtrip():
    m=Organism(1,"dynamic")
    x=np.eye(8)
    neutral=m.predict(0,x).copy()
    m.apply(Action("grow",0),0,0)
    np.testing.assert_array_equal(m.predict(0,x),neutral)
    m.live[0]=np.arange(8,dtype=float)+.5
    previous=m.predict(0,x)
    m.apply(Action("grow",1,0,"park"),1,1)
    assert isinstance(m.cold[0],bytes)
    np.testing.assert_array_equal(m.predict(0,x),previous)
    np.testing.assert_array_equal(m.predict(0,x,cold=False),neutral)
    m.apply(Action("wake",0,1,"prune"),0,2)
    assert m.routes[1] is None and not m.cold
    np.testing.assert_array_equal(m.predict(0,x),previous)
    v=Organism.restore(m.snapshot())
    assert v.snapshot()==m.snapshot()
    m.check()


def test_sparse_update_matches_torch_autograd():
    gen=np.random.default_rng(841)
    m=Organism(2,"dynamic")
    m.apply(Action("grow",0),2,0)
    m.apply(Action("grow",1),4,1)
    m.common=gen.normal(size=8)
    m.live={i:gen.normal(size=8) for i in range(2)}
    x=gen.normal(size=(16,8))
    rx=gen.normal(size=(8,8))
    y,ry=gen.choice([-1.,1.],size=16),gen.choice([-1.,1.],size=8)
    tags=np.array([2,4,2,4,4,2,4,4])
    g,w=(torch.tensor(v,dtype=torch.float64,requires_grad=True) for v in (m.common,m.live[1]))
    a,b=torch.tensor(x),torch.tensor(rx)
    z=a[:,1]+a@(g+w)
    p=b[:,1]+b@g+torch.where(torch.tensor(tags==4),b@w,b@torch.tensor(m.live[0]))
    loss=torch.cat((z-torch.tensor(y),p-torch.tensor(ry))).square().mean()/2
    dg,dw=torch.autograd.grad(loss,(g,w))
    start=m.clone()
    m.update(4,x,y,rx,ry,tags)
    np.testing.assert_allclose(m.common,(g-.09*dg).detach().numpy())
    np.testing.assert_allclose(m.live[1],(w-.36*dw).detach().numpy())
    np.testing.assert_array_equal(start.live[0],m.live[0])


@pytest.mark.parametrize("kind",("dynamic","fixed","noarchive","shared"))
def test_all_legal_actions_obey_budget_and_twins_are_isolated(kind):
    st,_=stream_and_banks()
    gen=rng("technical exploration",kind)
    for cap in BUDGETS:
        m=Organism(cap,kind)
        for t,e in enumerate(st):
            original=m.snapshot()
            actions=m.actions()
            for action in actions:
                twin=m.clone()
                twin.apply(action,e.task,t)
                fit_visit(twin,e,steps=1)
                twin.check()
                assert m.snapshot()==original
            m.apply(actions[int(gen.integers(len(actions)))],e.task,t)
            fit_visit(m,e,steps=2)
            m.check()
            assert m.snapshot()==Organism.restore(m.snapshot()).snapshot()


def test_attainable_shrink_and_archive_loss():
    m=Organism(2,"dynamic")
    for i in (0,1):
        m.apply(Action("grow",i),i,i)
    a=Action("reuse",1,0,"park")
    assert a in m.actions()
    m.apply(a,1,2)
    assert len(m.live)==1
    m.apply(Action("grow",2),2,3)
    m.apply(Action("grow",3,1,"park"),3,4)
    assert 0 not in m.cold and m.routes[0] is None and 1 in m.cold
    m.check()


def test_four_probes_get_exactly_the_same_inputs():
    st,_=stream_and_banks()
    for kind in ("dynamic","fixed"):
        m=Organism(2,kind)
        actions,x,_=public_features(m,st[0],0,4)
        assert len(actions)==4 and x.shape==(4,62)
        assert all(a in m.actions() for a in actions)
        assert actions==limited_menu(m.actions(),0,st[0].task,4)


def test_three_passes_and_censoring():
    st,banks=stream_and_banks()
    before=stream_hash(st)
    _,specs,origins=task_plan("TECH",1,"TRAIN")
    judge=panels("TECH",1,"TRAIN",banks["current"],"independent",64)
    m,stages=follow(st,2,"dynamic","rule",{})
    snapshot=m.snapshot()
    rec=recovery_twins(m,st,"TECH",1,specs,banks["support"])
    summary=score_trajectory(dict(stages=stages,recovery=rec),judge,judge,judge,specs,origins)
    assert summary["recovery"]["sham_hit"]==0
    assert 0<=summary["metrics"]["retention"]<=1 and len(stages)==12
    assert m.snapshot()==snapshot and stream_hash(st)==before
    x,y,n,_=collect_twins(st[:2],judge,1,"dynamic",rng("short"))
    assert len(x)==sum(n)==len(y)
    assert all(abs(vsum)<1e-12 for vsum in np.add.reduceat(y,np.r_[0,n.cumsum()[:-1]]))
