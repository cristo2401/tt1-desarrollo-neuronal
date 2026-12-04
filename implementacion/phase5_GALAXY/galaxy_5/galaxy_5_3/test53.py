import numpy as np
import pytest
from anatomy53 import Body,CODES,padded_memory,preview,select
from common53 import ratio
from life53 import Learner,Router,environment,example_roles,rules
from risk53 import policy
from sensors53 import banks,DOMAINS
from development import menu,commit,update,Plan
from organism import Action
from analysis53 import recovery,route_map
from sensor_entry53 import MeanBins
import torch


@pytest.mark.parametrize("cap",(1,2))
def test_budgeted_previews_match_original_r13_on_real_inputs(cap):
    visits=environment("principal",0)[0]; learner=Learner("paired",cap);adn=policy()
    for t,v in enumerate(visits):
        tag=v.task;bit=t%2;model=learner.body.heads[bit]
        mx,my,mt=padded_memory(learner.rows,bit);valid=mt>=0
        old=menu(adn.native.acquisition,model,t,tag,(mx[valid],my[valid],mt[valid]),(v.support_x,v.support_y[:,bit]))
        f=preview(model,t,tag,(mx,my,mt),v.support_x,v.support_y[:,bit],adn.native)
        ids=np.flatnonzero(f.legal)
        assert len(f.plans)==8 and [f.plans[i] for i in ids]==old.plans
        np.testing.assert_allclose(f.features[ids],old.features,rtol=3e-9,atol=3e-11)
        p=select(model,t,tag,(mx,my,mt),v.support_x,v.support_y[:,bit],"paired",adn)
        assert p==old.plans[adn.native.choose(old,"other_form")]
        learner.encounter(v,t,"known",adn,False)


@pytest.mark.parametrize("protect",(False,True))
def test_dense_two_head_update_equals_historic_gradient(protect):
    b=Body(2,"dynamic")
    for m in b.heads:m.apply(Action("grow",0),3,0)
    standard=b.heads[0].clone()
    g=np.random.default_rng(2);x=g.normal(size=(16,8));y=g.choice([-1.,1.],size=(16,2))
    rx=g.normal(size=(8,8));ry=g.choice([-1.,1.],size=(8,2));rt=np.full(8,3)
    mem=padded_memory([(r,v,3) for r,v in zip(rx,ry,strict=True)],0)
    a=Plan(Action("reuse",0),protect)
    guard=b.commit(a,4,1,mem); old=commit(standard,a,4,1,(rx,ry[:,0],rt))
    update(standard,4,(x,y[:,0],rx,ry[:,0],rt),old)
    b.update(4,x,y,rx,ry,rt,guard)
    np.testing.assert_allclose(b.heads[0].common,standard.common,atol=1e-13)
    np.testing.assert_allclose(b.heads[0].live[0],standard.live[0],atol=1e-13)


def test_router_without_task_or_labels_and_frozen_snapshot():
    r=Router(); a=np.array([.9,.1]);b=a[::-1]
    assert r.resolve(2,a,True)==4 and r.resolve(2,b,True)==5
    frozen=r.snapshot()
    assert r.resolve(2,b,False)==5 and r.resolve(2,a,False)==4 and r.snapshot()==frozen
    assert Router.restore(frozen).snapshot()==frozen
    assert route_map([dict(task=4,inferred=5),dict(task=5,inferred=4)])[4]==5


def test_disjoint_real_visits_and_output_formats():
    data=banks("principal",0,"public"); groups=example_roles(data,"principal",0)
    for k,d in enumerate(data):
        for c in np.unique(d[2]):
            all_ids=np.concatenate([groups[k,c,r] for r in (0,1,2)])
            assert len(np.unique(all_ids))==len(all_ids)
    visits,frozen,recover=environment("principal",0)
    assert (len(visits),len(frozen),len(recover))==(24,8,8)
    maps,_=rules("principal",0)
    np.testing.assert_array_equal(maps[0],maps[6])
    assert {len(set(m)) for m in maps}=={2,3,4}
    for v in visits+recover:
        assert len(set(v.evidence_ids))==8 and v.current_x.shape==(12,16,8)
        assert set(np.unique(v.current_y))<={-1.,1.}


def test_scratch_replay_and_zeroed_state_are_independent():
    env=environment("principal",0)[0]
    l=Learner("fixed",1);adn=policy()
    for t,v in enumerate(env[:3]):l.encounter(v,t,"inferred",adn,False)
    state=l.snapshot(); clone=Learner.restore(state);clone.body.zero()
    assert l.snapshot()==state and clone.snapshot()["replay"]==state["replay"] and clone.router.snapshot()==l.router.snapshot()
    assert all(not m.common.any() and all(not w.any() for w in m.live.values()) for m in clone.body.heads)
    assert len(l.rows)==48 and l.body.heads[0].serial==2


def test_censored_recovery_is_distinct_from_recovery_on_last_update():
    row=dict(before=.5,arrival=.5,steps={str(t):.7 for t in (1,2,4,8,12)})
    missed=recovery(row,.8,float);assert not missed["restored"] and missed["examples"]==192
    row["steps"]["12"]=.85
    yes=recovery(row,.8,float);assert yes["restored"] and yes["examples"]==192
    row["arrival"]=.9
    assert recovery(row,.8,float)["examples"]==0
    assert ratio([0]*24,[0]*24)["mean"] is None


@pytest.mark.parametrize("sz",(7,8))
def test_deterministic_pool_gradient(sz):
    x=torch.randn(2,3,sz,sz,dtype=torch.float64,requires_grad=True)
    a=MeanBins(2,3)(x);b=torch.nn.functional.adaptive_avg_pool2d(x,3)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(torch.autograd.grad(a.sum(),x)[0],torch.autograd.grad(b.sum(),x)[0])
