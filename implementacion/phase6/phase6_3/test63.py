"""Regressions for the matched dose, the independent student interface and transfer rules."""
import inspect
import json
import numpy as np
import pytest
from base63 import OUT,PILOT,unit
from calendar63 import ARMS,choose,mask
from ecology63 import Environment,novel_maps,stream_spec,structure,transfer_visit
from autonomy63 import isolated,follow
from stats63 import by_life,decisions
from teach63 import teach
from life53 import Learner
from sensors53 import ARITY

def test_exact_dose_all_phases_and_zero_help():
    for offset in (0,1):
        spec=dict(rails=np.array([0,1,1,0,1,0]),pulse=offset)
        expected={"constante":144,"gradual":72,"repartido":72,"intermitente":72,"tardio":72,"autonomo":0,"aleatorio":0}
        for name,n in expected.items(): assert mask(name,spec).sum()*12==n
        np.testing.assert_array_equal(mask("gradual",spec).sum(1),[2,2,1,0,1,0])
        np.testing.assert_array_equal(mask("repartido",spec).sum(1),np.ones(6))
        np.testing.assert_array_equal(mask("intermitente",spec).sum(1),[2*((i%2)==offset) for i in range(6)])

def test_quota_preserves_slot_order_and_ties():
    for arity in (2,3,4):
        y=np.arange(12)%arity
        scores=np.arange(12,dtype=float)
        idx=choose(y,scores)
        assert len(set(idx))==8 and np.array_equal(y[idx],y[:8])
        np.testing.assert_array_equal(choose(y,np.ones_like(scores)),np.arange(8))
        assert scores[idx].sum()>scores[:8].sum()

def test_no_mentor_model_or_judge_can_be_opened_after_withdrawal():
    assert list(inspect.signature(follow).parameters)==["snapshot","world","k","stream","maps","age"]
    with isolated(PILOT,0):
        for target in (unit("vault",PILOT,0),unit("teaching",PILOT,0),OUT/"sensors/judge/forbidden.npz",
                       OUT/"sensors/lesson/63_piloto_000_externo_0.npz"):
            with pytest.raises(PermissionError): target.read_bytes()
        assert unit("detached",PILOT,0).read_bytes()

def test_same_student_and_stream_when_instructor_unavailable():
    world=Environment(PILOT,0,student_only=True)
    start,_=world.pupil(0,1,"alumno")
    spec=stream_spec(world,0,1,"nuevo")
    a,ar,_=teach(world,0,1,"nuevo",start,spec,"gradual",None,1)
    b,br,_=teach(world,0,1,"nuevo",start,spec,"autonomo",None,1)
    assert a==b and np.array_equal(ar["order"],br["order"]) and (ar["query"]==-1).all()
    assert a["total"]==96 and a["total"]-start["total"]==96

def test_transfer_semantics_and_ids():
    w=Environment(PILOT,0,student_only=True)
    for k in range(4):
        s=stream_spec(w,k,2,"nuevo");original=w.maps[w.tasks[k]]
        near,far=novel_maps(w,k)
        assert (near!=original).sum()==2 and len({structure(x) for x in (original,near,far)})==3
        np.testing.assert_array_equal(np.bincount(near),np.bincount(far))
        ids=np.r_[s["groups"].ravel(),s["support"].ravel(),s["d_bank"],s["d_support"]]
        assert len(set(ids))==len(ids)==272
        assert len(set(s["d_current"].ravel()[:64]))==64
        n,f=(transfer_visit(w,k,s,rule) for rule in (near,far))
        assert np.array_equal(n.current_x,f.current_x) and np.array_equal(n.signature,f.signature)
        assert set(np.unique(n.current_y))<=set((-1,1))

def test_bootstrap_unit_weights_status_not_forks():
    rows=[dict(life=0,status="nuevo",v=1),dict(life=0,status="lesionado",v=0),dict(life=0,status="lesionado",v=0),
          dict(life=1,status="nuevo",v=-1)]
    np.testing.assert_allclose(by_life(rows,lambda r:r["v"]),[.5])
    np.testing.assert_allclose(by_life(rows,lambda r:r["v"],False),[.5,-1])

def test_noninferiority_is_a_distinct_decision():
    def e(mean,lower): return dict(mean=mean,ci=[lower,.03])
    r={"contrastes":{"gradual-constante":{"A":[e(-.004,-.012)],"others":[e(.0,-.003)]},
                     "gradual-repartido":{"A":[e(.001,-.008)]}},
       "consultas":{"gradual":{"total":240},"constante":{"total":480}}}
    g=decisions(r)
    assert g["no_inferior_A"] and g["no_inferior_otras"] and g["mitad_consultas"] and not g["H6"]

def test_transfer_replay_reset_preserves_weights_and_clears_the_reservoir_clock():
    from diagnostic63 import intervene
    from lesions import read_student
    with np.load(unit("autonomy",PILOT,0,".npz"),allow_pickle=False) as f:
        saved=json.loads(f["checkpoints"].tobytes())[0][1]["delayed"]
    parent=read_student(saved)
    without=intervene(saved,"solo_pesos",1)
    assert without.body.snapshot()==parent.body.snapshot() and without.rows==[] and without.total==0
    only_memory=intervene(saved,"solo_replay",1)
    assert only_memory.snapshot()["replay"]==saved["replay"] and only_memory.total==parent.total
    assert all(not np.any(h.common) and all(not np.any(w) for w in h.live.values()) for h in only_memory.body.heads)
    assert parent.snapshot()==saved
