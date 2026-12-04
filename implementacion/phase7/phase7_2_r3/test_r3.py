from collections import Counter
import numpy as np
from arena72 import freeze
from games_r1 import cue_actor,randoms
from design_r3 import PANELS,N,CUTS,case,seed,digest
from endpoints_r3 import crossing,restricted,interval_ratio
from league_r3 import newborn
from cues_r3 import anchor,arrows,context,exam,profile,read_branch,sample,train_matches
from organism import Action


def test_four_orders_and_third_cue_are_balanced():
    for p in PANELS:
        cells=[case(p,i) for i in range(N)]
        assert set(Counter(c["order"] for c in cells).values())=={32}
        assert set(Counter(c["cell"] for c in cells).values())=={4}
        for i,c in enumerate(cells):
            sig,x,truth=context(p,i)
            assert np.abs(sig[:2]-sig[2]).sum(1).argmin()==("A","B").index(c["near"])
            assert np.all((truth[:,(np.arange(4)+2)%4]-truth)%4==2)
            assert len({tuple(w) for w in x[:,0]})==3


def test_recovery_counts_confirmed_time_and_keeps_censoring():
    assert crossing([80.,1.,1.],80.)==0
    assert crossing([79.,80.,81.,79.,81.,82.,80.],80.)==6
    assert crossing([79.,80.,81.],80.) is None
    assert restricted(None)==96
    reps=np.array([[0,1],[0,0],[1,1]])
    assert interval_ratio([10,20],[1,3],reps)[0]==7.5
    assert interval_ratio([0,0],[0,0],reps) is None


def test_public_actor_matches_native_for_nontrivial_weights():
    key=(0,2,"integrado",0);ctx=context("prueba",0)
    m=newborn("prueba",key)
    for i,h in enumerate(m.body.heads):
        h.common[:]=np.linspace(-1.,2+i,8)
        h.live[0][:]=np.linspace(2-i,-.7,8)
    v=profile(m,ctx)
    a=arrows(551)[None]
    for t in (0,1):
        actual=cue_actor([freeze(m)],a,np.full_like(a,ctx[0][t].argmax()),np.array([991],dtype=np.uint64),True)
        np.testing.assert_allclose(actual[1][2][0],v.p[t,a[0]])
        np.testing.assert_array_equal(actual[0],sample(v.p[t,a],randoms(np.array([991],dtype=np.uint64))))


def test_exams_frozen_and_common_randomness():
    k=(9,2,"integrado",0);p="prueba";m=newborn(p,k);ctx=context(p,9);v=profile(m,ctx)
    state=digest(m.snapshot())
    assert exam(p,k,v,2,16,1)==exam(p,(9,1,"reusar",0),v,2,16,1)
    trace=train_matches(p,[k],[v],[v],2,0,[1])[0]
    assert set(trace)=={"x","z","p","tag","action","reward","signature"}
    assert np.array_equal(trace["signature"],ctx[0][1])
    assert digest(m.snapshot())==state
    practice={seed(p,9,"practica",b,e) for b in range(5) for e in range(48)}
    exams={seed(p,9,"examen",b,c,t,j) for b in range(5) for c in CUTS for t in range(3) for j in range(24)}
    assert not practice & exams


def test_physical_diagnostics_distinguish_shared_archive_and_deleted():
    key=(1,2,"integrado",0);m=newborn("prueba",key);ctx=context("prueba",1)
    m.router.resolve(0,ctx[0][0],True)
    ref=anchor(m,profile(m,ctx),0,0)
    def probe():
        return read_branch(m,profile(m,ctx),ctx,0,ref,[0,1,2],{})
    assert probe()["state"]=="compartida"
    for h in m.body.heads:
        h.apply(Action("grow",1),1,1)
    m.router.resolve(0,ctx[0][1],True)
    assert probe()["state"] in ("compartida","exclusiva")
    for h in m.body.heads:
        h.apply(Action("grow",2,0,"park"),0,2)
        h.common[4]+=.5
    a=probe()
    assert a["state"]=="archivo" and a["original_available"] is not None
    assert abs(a["common_effect"]+a["local_route_effect"]-a["natural"]+ref["score"])<1e-10
    for h in m.body.heads:
        h.apply(Action("grow",3,1,"park"),1,3)
    assert probe()["state"]=="eliminada" and probe()["original_available"] is None
