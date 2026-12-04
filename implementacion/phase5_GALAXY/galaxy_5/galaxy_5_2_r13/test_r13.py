"""Regressions for the terminal counterfactual, paired sampling and native deployment."""
from collections import Counter

import numpy as np
import pytest

from active_r10 import LabelOracle
from analysis_r13 import ratio
from arena_r13 import CAPS,J_WEIGHTS,alternative,flags,judge,schedule
from development import Plan,menu
from followup_r12 import continue_path
from fork_r13 import contribution,fork,other_future,prefix_step,reference_path
from neurodev_galaxy2.durability import save_json,load_json
from organism import Organism
from policy_r12 import DevelopmentController
from policy_r13 import ARMS,CELLS,TerminalController,siblings
from rollout_r13 import score,trajectories
from test_r12 import fake_banks
from train_r13 import BASE_REPS,RESERVE_REPS,matched_states,protection_gaps
from trajectory_r12 import trajectory
from twins_r12 import fork as old_fork


def sandbox(cap):
    bank = fake_banks()
    bank["A_witness"] = bank["A_teacher"]
    s = schedule("R13_software",1,"TRAIN","main",5,bank)
    hist = DevelopmentController.load()
    paid,ref = reference_path(hist.acquisition,s.events,cap)
    judges = [judge("R13_software",1,"TRAIN","main",5,bank,k,128) for k in ("teacher","witness")]
    return bank,s,hist,paid,ref,judges


@pytest.mark.parametrize("cap",CAPS)
def test_true_j_agrees_with_complete_historic_scorer_for_every_alternative(cap):
    bank,s,hist,paid,refs,judges = sandbox(cap)
    actual = trajectory(hist,s.events,cap,"protect_r11",paid)
    gates = flags(s.sequence,s.identities)
    model,prefix = Organism(cap,"dynamic"),np.zeros((1,5))
    for t,v in enumerate(s.events):
        e = v.stream
        fr = menu(hist.acquisition,model,t,e.task,e.memory,paid[t].presented(v.pool_x))
        before = model.snapshot()
        for p in fr.plans:
            suffix = continue_path(model,hist,s.events,paid,t,(p,fr.novel),"r11")
            official = score(actual[:t]+suffix,cap,s.identities,judges[0])["metrics"]
            y = fork(hist.acquisition,model,p,t,s.events,paid,judges[0],gates,prefix[0])
            expected = [official[k] for k in ("J","transfer","retention","early","acquire","grow")]
            np.testing.assert_allclose(y[1:],expected,rtol=0,atol=1e-13)
            assert y[0]==pytest.approx(old_fork(hist.acquisition,model,p,t,s.events,paid,judges[0])[-1],abs=1e-13)
        assert model.snapshot()==before
        prefix+=prefix_step(model,Plan.unpack(actual[t]["plan"]),t,e,gates[t],judges[:1])
        assert model.snapshot()==actual[t]["post"]


def test_conditional_future_preserves_observed_history_and_reservoir():
    b,s,h,paid,ref,judges = sandbox(2)
    changed = 0
    for t in (1,3,6,9,11):
        alt,p = other_future(h.acquisition,s,t,b,paid,ref,2)
        again = alternative(s,t,b)
        assert all(x is y for x,y in zip(s.events[:t+1],alt[:t+1],strict=True))
        assert paid[:t+1]==p[:t+1]
        seq = [v.stream.task for v in alt]
        assert Counter(seq)==Counter(s.sequence) and len(flags(seq,s.identities))==12
        if t<11:
            for x,y in zip(s.events[t+1].stream.memory,alt[t+1].stream.memory,strict=True):
                np.testing.assert_array_equal(x,y)
            changed += int(not np.array_equal(s.events[t+1].pool_x,alt[t+1].pool_x))
            for v,q,support in zip(alt[t+1:],again[t+1:],p[t+1:],strict=True):
                np.testing.assert_array_equal(v.stream.current_x,q.stream.current_x)
                assert len(set(support.indices))==8 and np.array_equal(v.pool_y[support.indices],support.labels)
    assert changed==4


def test_matching_uses_only_screening_reserve_and_exact_action_counts():
    rows = []
    for parent in (0,1):
        for rep in range(BASE_REPS+RESERVE_REPS+1):
            for t,size in ((1,3),(4,5),(7,7)):
                rows.append([parent,rep,rep%2,1,t,size,0])
    meta = np.array(rows)
    gaps = np.where(meta[:,1]%5==0,.1,-1.)
    a,b = matched_states(meta,gaps)
    base = meta[:,1]<BASE_REPS
    out = meta[:,1]>=BASE_REPS+RESERVE_REPS
    assert a[base].all() and b[base].all() and not np.any((a|b)&out)
    for key in {(r[0],r[3],r[4],r[5]) for r in meta}:
        i = (meta[:,[0,3,4,5]]==key).all(axis=1)
        assert np.sum(a&i)==np.sum(b&i)
    assert sum(gaps[b]>=.01)>=sum(gaps[a]>=.01)
    gaps[base|out] = 1e8
    aa,bb = matched_states(meta,gaps)
    assert np.array_equal(a,aa) and np.array_equal(b,bb)


def test_rare_label_requires_better_than_all_ordinary_choices():
    y = np.zeros((5,2,7))
    y[:,:,1] = [[.5,.6],[.47,.58],[.49,.56],[.52,.59],[.41,.56]]
    gap = protection_gaps(y,np.array([0,0,2,1,1]),[0],[5])[0]
    np.testing.assert_allclose(gap,[.02,-.01],rtol=0,atol=1e-12)


class ReadColumn:
    def __init__(self,key):
        self.key = key
    def predict(self,x):
        return 100*x[:,self.key]


def dummy():
    hist = DevelopmentController.load()
    models = {cell:{"trees":{name:{"fit":{"kind":"trees","model":ReadColumn(index)},"scale":1.} for
                                  name,index in (("direct",0),("pair",1))}} for cell in CELLS}
    return TerminalController(hist,models,dict(kind="trees",form="paired",ratio=.08))


def test_paired_scores_tie_protected_plan_to_its_own_source():
    from development import Frame
    from organism import Action
    ps = [Plan(Action("reuse",0)),Plan(Action("wake",2,0,"park")),Plan(Action("grow",3,0,"park"))]
    ps += [Plan(ps[0].action,True),Plan(ps[1].action,True)]
    f = Frame(ps,np.array([[20.,0],[.02,0],[.03,0],[.90,-.01],[-.9,.04]]),0,2,3,1,True)
    ctl = dummy()
    assert siblings(ps).tolist()==[0,1,2,0,1]
    assert ctl.choose(f)==4 and ctl.choose(f,"other_form")==3 and ctl.choose(f,"no_protect")==2
    assert ctl.choose(f,"j_natural",dict(kind="trees",form="paired",ratio=1.))==0


@pytest.mark.parametrize("cap",CAPS)
def test_shared_and_autonomous_computation_reproduce_individual_deployment(cap):
    bank,s,hist,paid,ref,j = sandbox(cap)
    p = dummy()
    methods = {m:(m,None) for m in ("r11","r12","j_enriched","no_protect")}
    for common in (paid,None):
        together = trajectories(p,s.events,cap,methods,common)
        for m in methods:
            official = trajectory(p,s.events,cap,m,common)
            assert together[m]==official
        if common is None:
            for k in ("r11","r12"):
                historic = trajectory(hist,s.events,cap,"r11" if k=="r11" else "long")
                assert historic==together[k]


def test_handles_zero_opportunity_and_pooled_cluster_ratios(tmp_path):
    zero = ratio([0]*24,[0]*24)
    assert zero["mean"] is None and zero["valid_draws"]==0
    e = ratio([1,0]+[0]*22,[2,8]+[0]*22)
    assert e["mean"]==.1 and 0<e["valid_draws"]<=20000
    path=tmp_path/"ratios.json"
    save_json(path,dict(empty=zero,observed=e))
    assert load_json(path)["observed"]==e


def test_real_callback_stops_after_eight():
    _,s,h,_,_,_ = sandbox(1)
    v=s.events[0]
    p=dummy()
    oracle=LabelOracle(v.pool_y)
    def bounded(ix):
        assert len(ix)==4 and len(oracle.ordered)+len(ix)<=8
        return oracle.request(ix)
    result=p.propose(Organism(1,"dynamic"),0,v.stream.task,v.stream.memory,v.pool_x,bounded)
    assert result.support.indices==oracle.ordered and len(set(oracle.ordered))==8
