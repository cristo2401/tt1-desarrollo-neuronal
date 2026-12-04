import numpy as np
from arena72 import freeze
from design_r2 import ticket,digest
from development_r1 import proposal,commit,local_weights,responding_source
from player_r2 import Member,configure_start,observe,execute,layout,FEATURES,rule
from games_r1 import cue_match
from worlds_r2 import match,practice,evaluate

def educated():
    m=Member(2,12)
    for e in range(12):
        t=practice("opuesta","test",[(0,0)],[m],["azar"],"educar",e,"A")[0]
        if e==3:
            review=proposal(m,t)
            commit(m,t,review,"solo_ruta")
        else:
            m.practice(t)
    m.fix_reference()
    return m

def opportunity(setup):
    m=educated()
    configure_start(m,setup)
    for e in range(4):
        t=practice("opuesta","test",[(0,0)],[m],["azar"],"exponer",e,"B")[0]
        if e<3:
            m.practice(t)
    return m,t

def test_cue_parity_no_hidden_features_and_split():
    m=educated()
    batch=[ticket("opuesta","test",0,0,"paridad",i,i%2) for i in range(12)]
    assert batch==[ticket("continua","test",0,0,"paridad",i,i%2) for i in range(12)]
    assert batch[0].world!=ticket("opuesta","replica",0,0,"paridad",0,0).world
    args=([freeze(m)]*12,["referencia"]*12,batch,"mixta",True)
    r1=cue_match(*args)
    op=match("opuesta",*args)
    compatible=match("continua",*args)
    giro=match("giro",*args)
    assert np.array_equal(r1[0],op[0]) and np.array_equal(r1[2],op[2])
    for tr,t1,t2,t3 in zip(r1[1],op[1],compatible[1],giro[1],strict=True):
        for k in tr:
            assert np.array_equal(tr[k],t1[k])
            if k!="reward":
                assert np.array_equal(t1[k],t2[k]) and np.array_equal(t1[k],t3[k])
    assert not np.array_equal(op[2],compatible[2])

def test_capacity_interventions_start_identically_and_allocator_respects_routes():
    m=educated()
    for setup in ("unica","libre","inactiva"):
        v=m.clone(); configure_start(v,setup)
        assert freeze(m)==freeze(v)
        v,t=opportunity(setup)
        rev=proposal(v,t)
        _,info=layout(v,rev)
        assert info["new_tag"] and info["other_at_risk"]==int(setup=="unica")
        assert info["idle"]==int(setup=="inactiva") and info["free"]==int(setup=="libre")
        x,_=observe(v,t,rev)
        assert rule(x)==("reusar" if setup=="unica" else "explorar")

def test_matched_cost_and_uniform_on_every_public_input():
    from learner71 import distribution,COMPASS
    for setup in ("libre","inactiva","unica"):
        p,t=opportunity(setup)
        r=proposal(p,t)
        copy=p.clone()
        old=execute(copy,t,r,"copia")
        new=execute(p,t,r,"explorar")
        for f in ("after","source","victim","removal","lost_routes"):
            assert old[f]==new[f]
        assert old["site_tv"]==0 and new["site_tv"]>0
        # Include the reward skip of MorphoArena and arbitrary public vectors.
        x=np.random.default_rng(813).normal(size=(32,8))
        common=np.column_stack([h.common for h in p.body.heads])
        z=x[:,1,None]+x@(common+local_weights(p,new["source"]))
        np.testing.assert_allclose(distribution(z,COMPASS),.25,rtol=0,atol=1e-14)

def test_checkpoint_owns_support_and_replays_decision():
    m,t=opportunity("libre")
    snap=m.snapshot();stamp=digest(snap)
    v=Member.restore(snap)
    results=[]
    for p in (m,v):
        rev=proposal(p,t)
        x,info=observe(p,t,rev)
        ev=execute(p,t,rev,"explorar")
        results.append(digest([x.tolist(),info,ev,p.snapshot()]))
    assert results[0]==results[1] and digest(snap)==stamp
    assert len(FEATURES)==46

def test_public_learner_can_receive_changed_rewards_but_observes_no_exam_answers():
    m=educated()
    batch=[ticket("opuesta","test",2,0,"pares",j,j%2) for j in range(8)]
    args=([freeze(m)]*8,[freeze(m)]*8,batch,"mixta",True)
    a=match("opuesta",*args)[1]
    b=match("continua",*args)[1]
    assert any(not np.array_equal(t["reward"],s["reward"]) for t,s in zip(a,b))
    assert set(a[0])=={"x","z","p","tag","action","reward","signature"}

def test_exported_trigger_and_cost_of_forgetting():
    from selector_r2 import decisions,fit_estimator,predict
    rng=np.random.default_rng(82)
    x=rng.normal(size=(128,len(FEATURES)))
    y=np.column_stack((x[:,0],x[:,2],x[:,0]-x[:,1],x[:,1]+x[:,2]))
    forest=fit_estimator("bosque4",x,y)
    assert np.allclose(predict(forest,x),np.vstack([predict(forest,v) for v in x]))
    pred=np.array([[[0.,2.],[-15.,30.]], [[0.,0.],[1.,20.]]])
    assert decisions(pred,1.5,1.5).tolist()==[0,2]
