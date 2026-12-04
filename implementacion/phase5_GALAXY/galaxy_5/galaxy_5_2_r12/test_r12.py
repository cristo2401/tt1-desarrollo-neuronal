"""Check physical protection, honest support, legacy parity and counterfactual horizon."""
from functools import lru_cache

import numpy as np
import pytest

from active_r10 import LabelOracle
from development import (GROW_COST, STRENGTH, Frame, Plan, acquire, advance, commit, common_support,
                         guard_matrix, menu, native_choice, update)
from organism import Action, Organism
from policy_r12 import DevelopmentController
from stop_r11 import StoppingController
from trajectory_r12 import score, trajectory
from twins_r12 import fork
from world_r12 import CAPS, NEIGHBORS, PUBLIC, RULES, design, judge_for, sensor_roles, world


@lru_cache(maxsize=1)
def legacy():
    return StoppingController.load()


def fake_banks():
    g = np.random.default_rng(123)
    return {s:{k:np.stack((-g.uniform(.6,1,64),g.uniform(.6,1,64))) for k in ("G","S")}
            for s in sensor_roles("A",(*PUBLIC,"teacher"))}


def setup_model():
    m = Organism(2,"dynamic")
    for i in range(2):
        m.apply(Action("grow",i),i,i)
    g = np.random.default_rng(897)
    m.common = g.normal(0,.15,8)
    for k in m.live:
        m.live[k] = g.normal(0,.24,8)
    mx = g.normal(size=(16,8))
    return m,(mx,g.choice([-1,1],len(mx)),np.repeat([0,1],8))


def test_rule_splits_and_shuffled_aliases():
    partitions = {}
    for split in ("TRAIN","CAL","EVAL"):
        bank = np.concatenate((RULES[split],1-RULES[split],NEIGHBORS[split]))
        partitions[split] = {tuple(r) for r in bank}
        for seed in range(25):
            seq,specs,identity = design("synthetic",0,split,"close",seed)
            assert len(seq)==12 and set(seq)==set(specs)
            assert all(tuple(tab) in partitions[split] for _,tab in specs.values())
            assert all(seq.count(k)==2 for k in specs)
            base = {u:next(specs[t][1] for t in seq if identity[t]==u) for u in range(4)}
            assert np.count_nonzero(base[0]!=base[2])==1 and np.count_nonzero(base[1]!=base[3])==1
    assert not partitions["TRAIN"] & partitions["CAL"]
    assert not partitions["TRAIN"] & partitions["EVAL"]
    assert not partitions["CAL"] & partitions["EVAL"]


def test_projection_solves_primal_and_preserves_null_space():
    m,memory = setup_model()
    sx,sy,tags = memory
    m.apply(Action("reuse",1),2,2)
    transform = guard_matrix(m,2,memory)
    tied = (tags==1)[:,None]
    jac = np.column_stack((sx,sx*tied))
    gradient = np.arange(16)-8.
    expected = np.linalg.lstsq(np.vstack((np.eye(16),np.sqrt(STRENGTH/len(sx))*jac)),
                               np.r_[gradient,np.zeros(len(sx))],rcond=None)[0]
    np.testing.assert_allclose(transform@gradient,expected,atol=1e-12)
    assert np.linalg.norm(jac@expected)<np.linalg.norm(jac@gradient)
    sparse = (sx[:2],sy[:2],tags[:2])
    g = guard_matrix(m,2,sparse)
    d = np.r_[np.zeros(8),np.ones(8)]
    np.testing.assert_allclose(g@d,d,atol=1e-14)


def test_protected_step_uses_real_weights_and_allocates_no_slot():
    m,memory = setup_model()
    base = m.snapshot()
    ref,prot = m.clone(),m.clone()
    act = Action("reuse",1)
    commit(ref,Plan(act),2,2,memory)
    g = commit(prot,Plan(act,True),2,2,memory)
    x,y,tags = memory
    old = prot.predict_tags(tags,x)
    arr = (x[:6],y[:6],*memory)
    update(ref,2,arr)
    update(prot,2,arr,g)
    assert set(prot.live)==set(ref.live)=={0,1} and not prot.cold
    assert np.linalg.norm(prot.predict_tags(tags,x)-old)<np.linalg.norm(ref.predict_tags(tags,x)-old)
    assert m.snapshot()==base
    with pytest.raises(ValueError):
        commit(m,Plan(Action("grow",2,0,"prune"),True),2,2,memory)


def test_only_other_contexts_are_protected():
    m,(x,y,tags) = setup_model()
    assert guard_matrix(m,1,(x,y,np.ones(len(y),dtype=int))) is None
    a = guard_matrix(m,1,(x,y,tags))
    b = guard_matrix(m,1,(x[tags==0],y[tags==0],tags[tags==0]))
    np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("cap",CAPS)
def test_matched_receipts_and_native_decisions_match_r11(cap):
    bank = fake_banks()
    env,identity = world("synthetic",0,"TRAIN","main",bank)
    old = legacy()
    receipts = common_support(old.acquisition,env,cap)
    m = Organism(cap,"dynamic")
    ctl = DevelopmentController(old.acquisition)
    tr = trajectory(ctl,env,cap,"r11",receipts)
    own = trajectory(ctl,env,cap,"r11")
    assert tr == own
    for t,(v,p,s) in enumerate(zip(env,receipts,tr,strict=True)):
        e = v.stream
        oracle = LabelOracle(v.pool_y)
        ans = old.propose(m,t,e.task,e.memory,v.pool_x,oracle.request,"fixed8")
        assert ans.indices==p.indices==oracle.ordered and ans.labels==p.labels
        assert s["plan"]==Plan(ans.action).pack()
        m = Organism.restore(s["post"])
    result = score(tr,cap,identity,judge_for("synthetic",0,"TRAIN","main",bank,"teacher",size=128))
    z = result["metrics"]
    assert z["J"]==pytest.approx(z["quality"]-GROW_COST*z["grow"]) and z["adapt"]==0


def test_native_acquisition_does_not_inspect_suffix():
    env,_ = world("synthetic",0,"TRAIN","main",fake_banks())
    v = env[0]
    old = legacy()
    m,memory = setup_model()
    batches = []
    oracle = LabelOracle(v.pool_y)
    def limited(ix):
        batches.append(len(ix))
        assert sum(batches)<=8
        return oracle.request(ix)
    paid = acquire(old.acquisition,m,2,2,memory,v.pool_x,limited)
    other = v.pool_y.copy()
    other[np.setdiff1d(np.arange(64),paid.indices)] *= -1
    repeated = acquire(old.acquisition,m,2,2,memory,v.pool_x,LabelOracle(other).request)
    assert batches==[4,4] and paid==repeated


def test_lookahead_has_no_effect_on_short_utility_or_parent():
    bank = fake_banks()
    env,_ = world("synthetic",1,"TRAIN","main",bank,4)
    judge = judge_for("synthetic",1,"TRAIN","main",bank,"teacher",4,128)
    a = legacy().acquisition
    paid = common_support(a,env,1)
    model = Organism(1,"dynamic")
    changed = 0
    for t,v in enumerate(env):
        e = v.stream
        state = model.snapshot()
        frame = menu(a,model,t,e.task,e.memory,paid[t].presented(v.pool_x))
        for p in frame.plans:
            full = fork(a,model,p,t,env,paid,judge)
            cut = fork(a,model,p,t,env[:t+1],paid[:t+1],judge)
            np.testing.assert_array_equal(full[[0,1,2,3,5]],cut[[0,1,2,3,5]])
            assert full[6]-cut[6]==pytest.approx(.30*(full[4]-cut[4]))
            changed += int(abs(full[6]-cut[6])>.01)
        assert state==model.snapshot()
        guard = commit(model,frame.plans[frame.legacy],e.task,t,e.memory)
        advance(model,e,guard)
    assert changed>0


class DummyValue:
    def predict(self,x):
        return 100*x[:,0]


def test_margin_ablation_and_legal_fallback():
    plans = [Plan(Action("reuse",0)),Plan(Action("grow",1)),Plan(Action("reuse",0),True)]
    f = Frame(plans,np.array([[5.],[.08],[.11]]),0,1,2,2,True)
    cfg = dict(kind="trees",margin=.10)
    p = DevelopmentController(None,{"long":{"trees":dict(kind="trees",model=DummyValue())}},{"long":cfg})
    assert p.choose(f,"long")==2 and p.choose(f,"no_protect")==0 and p.choose(f,"no_grow")==2
    assert p.choose(f,"long",dict(kind="trees",margin=.12))==0
    single = Frame([plans[1]],np.zeros((1,1)),0,0,0,0,True)
    assert p.choose(single,"no_grow")==0


def test_shape_validation_and_finite_features():
    model,memory = setup_model()
    x,y,tags = memory
    acq = legacy().acquisition
    f = menu(acq,model,2,2,memory,(x[:8],y[:8]))
    assert {p.kind for p in f.plans}=={"reuse","adapt","grow"} and f.features.shape==(5,112)
    assert f.plans[f.legacy]==native_choice(acq,model,2,2,memory,(x[:8],y[:8]))
    with pytest.raises(ValueError):
        menu(acq,model,2,2,memory,(x[:9],y[:9]))
