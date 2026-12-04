import numpy as np
from arena72 import freeze
from learner71 import Life
from design_r1 import seed,ticket,digest,RAMP
from games_r1 import cue_match, cue_board, cue_actor, points, randoms, public_x, OPPOSITE
from policies70 import draws
from development_r1 import PlayerR1, physical, proposal, commit, features
from trials_r1 import practice

def before_decision(cap=2):
    m=PlayerR1(cap,14)
    for e in range(4):
        t=practice("consigna","test",[(0,0)],[m],["azar"],"inicial",e,"A")[0]
        if e<3:
            m.practice(t)
    return m,t

def test_seeds_rng_and_counterbalanced_instruction():
    a=ticket("consigna","principal",3,0,"examen",2,0)
    b=ticket("consigna","principal",3,0,"examen",2,1)
    assert a.world==b.world and a.actor!=b.actor
    assert a.world!=ticket("consigna","replica",3,0,"examen",2,0).world
    arr,c=cue_board([a,b],"mixta")
    assert np.array_equal(arr[0],OPPOSITE[arr[1]]) and np.array_equal(c[0],c[1])
    assert c.sum(1).tolist()==[20,20] and np.all(np.max(public_x(arr,c)[...,2:6],axis=-1)==1)
    keys=np.array([a.actor,b.actor],dtype=np.uint64)
    assert np.array_equal(randoms(keys),np.stack([draws(keys,t)[:,0] for t in range(40)],axis=1))
    assert np.array_equal(points(np.array([-2,0,2])),[0,50,100])

def test_native_is_original_including_reservoir_and_router():
    m,t=before_decision()
    native=Life.restore(m.snapshot())
    native.update(t,structure=True)
    r=proposal(m,t)
    commit(m,t,r,"r13")
    assert digest(native.snapshot())==digest({k:v for k,v in m.snapshot().items() if k in native.snapshot()})

def test_gradual_neutral_copy_real_ramp_and_resume():
    m,t=before_decision()
    r=proposal(m,t)
    old=m.clone()
    event=commit(m,t,r,"gradual")
    assert event["site_tv"]==0. and not event["lost_resident"] and m.gate==0.
    assert np.array_equal(freeze(old)["weights"],freeze(m)["weights"])
    assert features(old,t,r).shape==(19,)
    for e in range(RAMP):
        assert m.gate==e/RAMP
        v=m.clone()
        assert digest(freeze(v))==digest(freeze(m))
        trace=practice("consigna","test",[(0,0)],[m],["azar"],"rampa",e,"B")[0]
        source=m.new_source
        before=m.body.heads[0].live[source].copy()
        m.practice(trace)
        v.practice(trace)
        if e==0:
            assert np.array_equal(before,m.body.heads[0].live[source])
        assert digest(m.snapshot())==digest(v.snapshot())
    assert m.new_source==-1 and m.gate==1 and not m.reference.any()

def test_eviction_and_equal_anatomy_across_constructive_controls():
    m,t=before_decision(1)
    r=proposal(m,t)
    events=[]
    for arm in ("brusca","copia","gradual"):
        clone=m.clone()
        events.append(commit(clone,t,r,arm))
        assert physical(clone)["active"]==32 and len(clone.body.heads[0].live)==1
    assert len({str((e["lost_resident"],e["reassigned"],e["victim"],e["removal"])) for e in events})==1
    assert len(events[0]["lost_resident"])==1 and events[0]["site_tv"]>0
    assert events[1]["site_tv"]==events[2]["site_tv"]==0

def test_public_reward_reconstruction_and_seat_swap():
    m,t=before_decision()
    keys=[ticket("consigna","test",0,0,"actores",i,i%2) for i in range(12)]
    margin,tr,st=cue_match([freeze(m)]*12,["informado"]*12,keys,"mixta",True)
    assert np.array_equal(st[:,:2].sum(1)-40,margin)
    assert np.array_equal([v["reward"].sum() for v in tr],margin)
    assert all(np.array_equal(v["signature"],[.5,.5,0,0]) for v in tr)
    opposite,_,_=cue_match(["informado"]*12,["invertido"]*12,keys,"mixta")
    assert np.all(opposite==40)

def test_batch_order_independence_and_public_only():
    m,_=before_decision()
    keys=[ticket("consigna","test",0,0,"lote",i,i%2) for i in range(6)]
    out=cue_match([freeze(m)]*6,["referencia"]*6,keys,"B",True)
    for i,k in enumerate(keys):
        one=cue_match([freeze(m)],["referencia"],[k],"B",True)
        assert out[0][i]==one[0][0] and np.array_equal(out[2][i],one[2][0])
        for field in one[1][0]:
            assert np.array_equal(out[1][i][field],one[1][0][field])

def test_route_only_and_preserved_old_alias():
    m,t=before_decision(1)
    r=proposal(m,t)
    commit(m,t,r,"solo_ruta")
    # A new public instruction earns a distinct router tag. The same branch formerly served A.
    for e in range(4):
        t=practice("consigna","test",[(0,0)],[m],["azar"],"cambio",e,"B")[0]
        if e<3:
            m.practice(t)
    r=proposal(m,t)
    w=m.clone()
    plain=commit(w,t,r,"gradual")
    kept=commit(m,t,r,"reconectar")
    assert kept["before"]==plain["before"] and kept["victim"]==plain["victim"]
    assert kept["restored_routes"]==["0"] and plain["lost_routes"]==["0"]
    assert kept["after"]["total"]==plain["after"]["total"]

def test_snapshot_owns_the_complete_reservoir():
    m,t=before_decision()
    state=m.snapshot()
    initial=digest(state)
    assert state["memory"] is not m.memory
    assert state["memory"][0][0] is not m.memory[0][0]
    proposal(m,t)
    assert digest(state)==initial and state["age"]+1==m.age
