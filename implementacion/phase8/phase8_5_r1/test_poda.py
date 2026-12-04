import numpy as np
from birth80 import genome_for
from patrones import Patterns, risk


def test_local_causal_signal_and_insufficient_coverage():
    x=[1,0,1,0,0,0,1,-1]
    rows=[(x,0,1,(1.,0.,0.,0.))]*16
    common=np.zeros((8,2))
    local=common.copy()
    local[2]=[3,3]
    assert risk(rows,common,local,2)["harm"]>.30
    assert risk(rows,common,local,6)["harm"]==0
    assert risk(rows,common,local,5) is None
    assert risk(rows[:3],common,local,2) is None
    before=risk(rows,common,local,2)
    local[2]/=2
    assert risk(rows,common,local,2,True)==before


def test_attenuate_erase_and_resume_without_restoring_weight():
    c=Patterns(genome_for("fundador"),12,"pareado",34)
    for h in c.m.body.heads:
        h.live[0][:]=np.arange(8)+1.
    c.intervene(("atenua",0,2,None))
    assert all(h.live[0][2]==1.5 for h in c.m.body.heads)
    c.intervene(("borra",0,2,None))
    assert c.erased_count()==2 and all(h.live[0][2]==0 and h.live[0][3]==4 for h in c.m.body.heads)
    assert c.observe_trace({"tag":[0]})==(1,0)
    assert c.erased_count()==0 and all(h.live[0][2]==0 for h in c.m.body.heads)


def test_exact_reversal_and_yoked_schedule():
    a=Patterns(genome_for("fundador"),12,"pareado",34)
    for h in a.m.body.heads:
        h.live[0][:]=np.arange(8)+1.
    old=a.m.body.heads[0].live[0].copy()
    decision=a.matched(("atenua",0,2,None))
    a.intervene(decision)
    a.intervene(a.matched(("restaura",0,2,None)))
    np.testing.assert_array_equal(a.m.body.heads[0].live[0],old)
    assert a.pending=={} and a.erased_count()==0


def test_sampling_is_bounded_and_uses_only_experience():
    from patrones import Experience
    m=Experience(21)
    tr={"x":np.ones((40,8)),"action":np.zeros(40),"reward":np.ones(40),"signature":np.array([1,0,0,0])}
    for _ in range(100):
        m.observe(0,tr)
    assert len(m.rows[0])==128 and m.n[0]==400
