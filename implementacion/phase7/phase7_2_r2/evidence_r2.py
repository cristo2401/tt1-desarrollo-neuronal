"""Independent checks on published controls, sealed folds, raw trials, and policy inputs."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from design_r2 import (ROOT,OUT,KNOWN,WORLDS,SIZES,SETUPS,GROUP,ACTIONS,ARMS,seed,family,group_file,jobs,
                       digest,sha,read_group,save_json,load_json,verify,parallel)
from development_r1 import proposal,physical
from player_r2 import Member,observe,rule
from trials_r2 import simulate,bundle,common_event
from selector_r2 import read_policies
from worlds_r2 import evaluate

def check_group(job):
    kind,w,p,first=job
    record=read_group(group_file(*job))
    online=kind=="liga"
    held=p in ("principal","replica")
    arms=record["arms"]
    rows=record["rows"]
    assert [(r["league"],r["setup"],r["member"]) for r in rows]==[
        (i,s,j) for i in range(first,first+GROUP) for s in SETUPS for j in (0,1)]
    for r in rows:
        assert r["identity"]==str(seed(family(w),p,kind,r["league"],r["member"],"nacer"))
    models=read_policies("aspirantes" if p=="ensayo" else "congelado") if online else {}
    for arm,ctl in models.items():
        events=[e for r in rows for e in r["arms"][arm]["events"]]
        ix=ctl.indices(np.asarray([e["features"] for e in events]))
        assert [ACTIONS[i] for i in ix]==[e["choice"] for e in events]
    keys,players,expected=[],[],[]
    events=0;growth=0
    for r in rows:
        if first==0:
            before=r["before"]
            assert digest(before)==r["pre_sha"]
            parent=Member.restore(before)
            t={k:np.asarray(v) for k,v in r["trace"].items()}
            rev=proposal(parent,t)
            x,info=observe(parent,t,rev)
        if not online:
            assert all(r["arms"][a]["peer"]==r["arms"]["reusar"]["peer"] for a in ACTIONS)
            ca=r["arms"]["copia"]["events"][0]; ex=r["arms"]["explorar"]["events"][0]
            for k in ("body","target","source","victim","lost_routes","removal"):
                assert ca[k]==ex[k]
            assert ca["site_tv"]==0.
        if online and held:
            f=r["arms"]["aprendido"]["events"]; y=r["arms"]["copia_acoplada"]["events"]
            assert [e["op"]=="grow" for e in f]==[e["op"]=="grow" for e in y]
            assert all(e["choice"] in ("reusar","copia") for e in y)
            assert [rule(e["features"]) for e in r["arms"]["regla"]["events"]]==[e["choice"] for e in r["arms"]["regla"]["events"]]
        for a in arms:
            d=r["arms"][a]
            assert len(d["peer"])==8 and len(d["events"])==(4 if online else 1)
            assert d["age0"]==52+r["offset"] and len(d["scores"])==5
            assert 32*64<=d["body_sum"]<=64*64
            if first==0:
                ev=common_event(parent.clone(),t,rev,x,info,d["events"][0]["choice"])
                assert np.allclose(ev["features"],d["events"][0]["features"],rtol=0,atol=1e-12)
                for key in ev.keys()-{"features","site_tv"}:
                    assert ev[key]==d["events"][0][key]
                assert abs(ev["site_tv"]-d["events"][0]["site_tv"])<1e-12
            events+=len(d["events"])
            growth+=sum(e["op"]=="grow" for e in d["events"])
            if "terminal" in d:
                assert digest(d["terminal"])==d["terminal_sha"]
                m=Member.restore(d["terminal"])
                assert m.age==d["age0"]+64 and m.identity==r["identity"] and m.new_source<0
                for head in m.body.heads:
                    head.check()
                keys.append((r["league"],r["member"]));players.append(m);expected.append(d["scores"][-1])
    if players:
        results=evaluate(record["rule"],p,keys,players,kind+"_examen")
        assert np.array_equal(results,expected)
    return len(rows),len(players),events,growth

def regenerate(job):
    actual=simulate(job)
    previous=read_group(group_file(*job))
    if digest(actual["rows"])!=digest(previous["rows"]):
        raise ValueError(f"falló la reproducción completa de {job}")
    return len(actual["rows"])

def blind_rewards(job):
    import trials_r2
    panel,first=job
    native=trials_r2.practice
    def masked(world,panel,keys,players,rivals,stream,e,mode):
        traces=native(world,panel,keys,players,rivals,stream,e,mode)
        if stream=="liga_exposicion":
            for t in traces:
                t["reward"]=np.zeros_like(t["reward"])
        return traces
    ctl=read_policies("congelado")["aprendido"]
    comparisons=[]
    with patch.object(trials_r2,"practice",masked):
        for w in ("opuesta","continua"):
            keys,setups,parents,traces,_,_=bundle("liga",w,panel,first)
            rows=[]
            for s,m,t in zip(setups,parents,traces,strict=True):
                pre=digest(m.snapshot())
                review=proposal(m,t)
                x,_=observe(m,t,review)
                rows.append((s,pre,digest(x.tolist()),ctl.choose(x)))
            comparisons.append(rows)
    assert comparisons[0]==comparisons[1]
    return [r[-1] for r in comparisons[0] if r[0]!="unica"]

def audit_partial(job):
    from partial_r2 import filepath,simulate as partial_sim,play,tuned,ARMS as OPTIONS
    p,i=job
    data=read_group(filepath(p,i))
    m,th=tuned()
    from selector_r2 import predict,decisions
    xx=np.array([r["features"] for r in data["rows"]])
    pred=predict(m,xx).reshape(-1,2,2)
    for arm,expected in (("original_r2",read_policies("congelado")["aprendido"].indices(xx)),
                         ("reajustado",decisions(pred,1.5,th))):
        assert [ACTIONS[k] for k in expected]==[r["arms"][arm]["choice"] for r in data["rows"]]
    assert [("reusar","explorar")[k] for k in decisions(pred[:,1:],1.5,th)]==[r["arms"]["sin_copia"]["choice"] for r in data["rows"]]
    keys,models,values=[],[],[]
    for r in data["rows"]:
        assert r["arms"]["copia"]["body"]==r["arms"]["explorar"]["body"]==48
        for arm in OPTIONS:
            a=r["arms"][arm]
            assert digest(a["terminal"])==a["final_sha"]
            keys.append((r["league"],r["member"]))
            models.append(Member.restore(a["terminal"]))
            values.append(a["scores"][-1])
    assert np.array_equal(play(p,keys,models,None,"juez"),values)
    if i==0:
        assert digest(partial_sim(p,i))==digest(data)
    return len(values)

def audit(workers=16):
    from risk53 import policy
    from partial_r2 import SPLITS,HELD
    policy()
    for n in ("registro_sello","aspirantes_sello","congelado_sello","confirmacion_sello",
              "parcial_registro","parcial_congelado_sello","parcial_sello"):
        verify(OUT/(n+".json"))
    assert not any((OUT/"gemelos"/p/"giro").exists() for p in ("ajuste","seleccion"))
    all_jobs=[*jobs("gemelos",("ajuste","seleccion"),KNOWN),*jobs("liga",("ensayo",),KNOWN),
              *jobs("gemelos",("principal","replica"),WORLDS),*jobs("liga",("principal","replica"),WORLDS)]
    stats=parallel(check_group,all_jobs,workers)
    replay=[j for j in all_jobs if j[3]==0 and j[2] in ("principal","replica")]
    replay.extend(j for j in all_jobs if j[3]==GROUP and j[1]=="giro")
    complete=parallel(regenerate,replay,workers)
    masked=parallel(blind_rewards,[(p,i) for p in ("principal","replica") for i in range(0,SIZES[p],GROUP)],workers)
    partial=parallel(audit_partial,[(p,i) for p in HELD for i in range(0,SPLITS[p],GROUP)],workers)
    obj=dict(groups=len(all_jobs),contexts=sum(r[0] for r in stats),rejudged_endpoints=sum(r[1] for r in stats),
             physical_events=sum(r[2] for r in stats),observed_constructions=sum(r[3] for r in stats),
             full_replayed_groups=len(replay),full_replayed_member_setups=sum(complete),
             partial_rejudged_endpoints=sum(partial),partial_full_replayed_groups=len(HELD),
             masked_paired_states=len(masked)*GROUP*2*len(SETUPS),masked_eligible_choices=dict(Counter(a for row in masked for a in row)),
             masked_different_decisions=0,verified=True)
    file=OUT/"auditoria.json"
    if file.exists():
        if load_json(file)!=obj:
            raise ValueError("la auditoría ya publicada cambió")
    else:
        save_json(file,obj)
    if (OUT/"integracion_sello.json").exists():
        from audit_union_r2 import audit_integration
        audit_integration(workers)
    return obj
