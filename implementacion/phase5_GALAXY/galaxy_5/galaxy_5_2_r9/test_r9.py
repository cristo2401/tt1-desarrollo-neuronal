from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch

from arena_r9 import (RULES,FIT_IDS,CAL_IDS,EVAL_IDS,PUBLIC,encounters,features,make,plan,rng,unbalanced)
from controller import decision,frame,representatives,remembered
from metric_r9 import LOSSES,branch_views,describe,embedding,make_encoder,objective,similarities
from organism import Action,Organism,fit_visit
from rollout_r9 import follow,grade_record
from streams import stream_hash


class Prior:
    def predict(self,x):
        return x[:,9]


def bank():
    return {k:np.array([-np.linspace(.80,1,96),np.linspace(.80,1,96)]) for k in ("G","S")}


def tech():
    return encounters("TECH",0,"TRAIN",0,"iid",{r:bank() for r in PUBLIC})


def test_rules_and_parents_disjoint():
    assert set(FIT_IDS).isdisjoint(CAL_IDS+EVAL_IDS) and set(CAL_IDS).isdisjoint(EVAL_IDS)
    groups=[]
    for rows in [*RULES.values(),unbalanced()]:
        groups.append({tuple(v) for r in rows for v in (r,1-r)})
    assert sum(map(len,groups))==len(set.union(*groups))
    for order in (0,1):
        seq,specs,origin=plan("TECH",order,"EVAL",0,"iid")
        assert len(seq)==12 and len(set(seq))==6
        seen={}
        for k in dict.fromkeys(seq):
            seen.setdefault(origin[k],[]).append(specs[k][0])
        assert sorted(len(v) for v in seen.values())==[1,1,2,2]
        assert all(set(v)=={"G","S"} for v in seen.values() if len(v)==2)


def test_rule_hidden_and_support_permutation_invariant():
    r=RULES["TRAIN"][0]
    x,y=make(bank(),("M",r),16,rng("tag"),"iid")
    x2,y2=make(bank(),("M",1-r),16,rng("tag"),"iid")
    assert np.array_equal(x,x2) and np.array_equal(y,-y2)
    ix=rng("shuffle").permutation(16)
    np.testing.assert_array_equal(describe(x,y),describe(x[ix],y[ix]))
    perm=describe(x,-y)
    np.testing.assert_array_equal(perm[:8],-describe(x,y)[:8])
    np.testing.assert_array_equal(perm[8:],describe(x,y)[8:])


def test_independent_support_and_replay():
    s=tech()
    assert stream_hash(s)==stream_hash(tech())
    coverage=[np.unique((v.support[0][:,1:4]>0)@np.array([1,2,4]),return_counts=True)[1] for v in s]
    assert any(len(c)<8 or set(c)!={2} for c in coverage)
    recorded=set()
    for e in s:
        fx,fy,ft=e.memory
        assert len(fy)<=48
        assert all((int(t),tuple(x),int(y)) in recorded for x,y,t in zip(fx,fy,ft,strict=True))
        recorded.update((e.task,tuple(x),int(y)) for x,y in zip(e.current_x.reshape(-1,8),e.current_y.ravel(),strict=True))


@pytest.mark.parametrize("kind",("dynamic","fixed"))
def test_challenges_all_available_stored_sources(kind):
    s=tech()
    m=Organism(2,kind)
    gen=rng("walk")
    for t,e in enumerate(s):
        options,total=representatives(m,e,t)
        assert total==len(m.actions()) and all(a in m.actions() for a in options)
        assert {a.source for a in options if remembered(m,a)}=={a.source for a in m.actions() if remembered(m,a)}
        alt=replace(e,support=(e.support[0],-e.support[1]))
        assert options==representatives(m,alt,t)[0]
        f=frame(m,e,t,Prior())
        saved=m.snapshot()
        assert len(f.actions)==4 and f.n<=4
        assert decision(f,"direct",1.,{}, {})<f.n and m.snapshot()==saved
        a=m.actions()[gen.integers(total)]
        m.apply(a,e.task,t)
        fit_visit(m,e)
        m.check()


@pytest.mark.parametrize("loss",LOSSES)
def test_metric_targets_and_gradients(loss):
    torch.manual_seed(12)
    q=torch.randn(3,6,4,24,requires_grad=True)
    s=torch.randn(3,6,3,24,requires_grad=True)
    def run(queries,views):
        return objective(torch.nn.functional.normalize(queries,dim=-1),torch.nn.functional.normalize(views,dim=-1),loss)
    a=run(q,s)
    b=run(q[:,[2,1,4,5,0,3]],s[:,[2,1,4,5,0,3]])
    torch.testing.assert_close(a,b)
    a.backward()
    assert torch.isfinite(a) and s.grad.abs().sum()>0 and q.grad.abs().sum()>0


def test_prototypes_and_fast_encoder():
    m=Organism(1,"dynamic")
    m.apply(Action("grow",0),0,0)
    m.live[0]=np.arange(8)*.1
    p=branch_views(m,0)
    m.apply(Action("grow",1,0,"park"),1,1)
    np.testing.assert_array_equal(branch_views(m,0),p)
    net=make_encoder()
    weights=[v.detach().numpy() for v in net.parameters()]
    np.testing.assert_allclose(embedding(p,weights),torch.nn.functional.normalize(net(torch.tensor(p)),dim=-1).detach().numpy(),atol=2e-7)
    enc={"proto":[weights]}
    pr=np.stack([p,branch_views(m,1)])[None]
    q=p[:1]
    a=similarities(q,pr,"proto",enc)
    np.testing.assert_allclose(a[:,::-1],similarities(q,pr[:,::-1],"proto",enc))


def test_direct_and_frozen_rollout_without_hidden_labels():
    stream=tech()
    tr=follow(stream,2,"dynamic","direct",.875,Prior(),{}, {},placebo=("tech",))
    _,specs,orig=plan("TECH",0,"TRAIN",0,"iid")
    panel={k:make(bank(),spec,64,rng(k)) for k,spec in specs.items()}
    result=grade_record(tr,panel,orig,panel)
    assert len(result["rows"])==12 and sum(s["alias"] for s in result["rows"])==2
    assert 0<=result["metrics"]["retention"]<=1
