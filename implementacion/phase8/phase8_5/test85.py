import numpy as np
from base72 import digest
from birth80 import genome_for
from desarrollo85 import EXTRA, Life, pedigree
from ensayo85 import delta_events, simulate
from relevo85 import Relay


def test_two_clean_births():
    f,c,m=pedigree(genome_for("fundador").to_dict(),np.random.default_rng(17))
    assert all(f.values[i]!=0 for i in EXTRA)
    assert c.values==f.values and c.genome_id!=f.genome_id
    assert c.parent_ids==m.parent_ids==(f.genome_id,)
    assert sum(a!=b for a,b in zip(c.values,m.values))==2
    life=Life(m,"mutante",32)
    assert life.m.age==0 and not life.m.memory and life.geometry()["total"]==32
    assert life.germ.genome_hash==m.genome_hash


def test_initial_scores_and_frozen_reader():
    r=Relay(15,1)
    for arm in ("una_mut","cuatro","historico","mutante"):
        life=Life(genome_for("fundador"),arm,12)
        before=digest(life.state())
        assert np.allclose(r.scores(life),25.)
        assert digest(life.state())==before


def test_deletion_is_physical_and_invariant():
    life=Life(genome_for("fundador"),"mutante",12)
    a=np.eye(4)[0]
    b=np.eye(4)[1]
    life.bind(0,a)
    life.m.age=16
    tr=dict(signature=b,tag=[0])
    first=life.geometry()
    assert life.review(tr)==[("crece",1)]
    second=life.geometry()
    assert delta_events(first,second)==[("crece",1)]
    # El nuevo residual interpola entre logits uniformes y la política servida.
    for head in life.m.body.heads:
        assert np.isclose(head.live[1][1],-(1-life.fidelity))
    life.m.age=112
    life.last_use[1]=112
    assert life.review(dict(signature=b,tag=[1]))==[("poda",0)]
    assert delta_events(second,life.geometry())==[("poda",0)]
    assert all(0 not in h.live and 0 not in h.cold and 0 not in h.routes.values() for h in life.m.body.heads)


def test_same_stream_and_clean_branch_ablation():
    w=Relay(12,0)
    a,b=(Life(genome_for("fundador"),"una_mut",13) for _ in range(2))
    row=simulate(w,{"a":a,"b":b},123,1)
    assert digest(row["a"])==digest(row["b"])
    assert row["a"]["events"]==[] and a.m.age==48
    assert any(np.any(h.common) for h in a.m.body.heads)


def test_one_allele_can_change_fate_at_identical_exposure():
    from dataclasses import replace
    from desarrollo85 import GROW
    base=genome_for("fundador")
    results=[]
    for allele in (-.8,.8):
        values=list(base.values)
        values[GROW]=allele
        g=replace(base,values=tuple(values))
        for arm in ("mutante","neutro"):
            life=Life(g,arm,17)
            life.bind(0,np.eye(4)[0])
            life.m.age=16
            events=life.review(dict(signature=np.array([.5,.5,0.,0.]),tag=[0]))
            results.append(bool(events))
    assert results == [True,True,False,True]


def test_exact_exam_agrees_with_enumeration():
    from learner71 import COMPASS
    relay=Relay(17,1)
    life=Life(genome_for("fundador"),"una_mut",12)
    life.m.body.heads[0].common=np.linspace(-1.,1.,8)
    life.m.body.heads[1].common=np.linspace(.5,-.3,8)
    independent=[]
    for targets in relay.truth:
        probabilities=[]
        for obs,target in zip(relay.x,targets):
            pair=np.array([obs@h.common+obs[1] for h in life.m.body.heads])
            weights=np.exp(np.array([pair@code for code in COMPASS]))
            probabilities.append(weights[target]/weights.sum())
        independent.append(100*np.mean(probabilities))
    np.testing.assert_allclose(relay.scores(life),independent)
