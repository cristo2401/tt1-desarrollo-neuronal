"""Replay held lives, establish R3 parity, reconstruct independent exams and inferential units."""
from collections import Counter
import numpy as np
from access_r4 import Cards,Option,apply,features,options,visible_cue
from cues_r3 import context,exam,profile,prof_hash
from design_r4 import (ROOT,OUT,R3,GROUP,HELD,SIZES,TASKS,CUTS,HORIZON,PAIRS,ROLL,ARMS,CONFIGS,case,
                       world,keys,seed,blockfile,receipt,read_group,load_json,save_json,verify,seal,
                       sha,digest,parallel)
from development_r1 import physical
from endpoints_r3 import interval_ratio
from integration_r2 import IntegratedController
from league_r3 import newborn,simulate_block as r3_block
from league_r4 import simulate
from player_r2 import Member
from policy_r4 import choice,FEATURES,frozen_config
import victims_r4 as victims

def until(curve,limit):
    if curve[0]>=limit:
        return 0
    qualified=np.asarray(curve[1:])>=limit
    runs=np.convolve(qualified.astype(int),np.ones(3,dtype=int),mode="valid")
    hit=np.where(runs==3)[0]
    return int(hit[0]+3) if len(hit) else None

def check_group(job):
    split,first=job
    held=split in HELD
    panel=world(split)
    counts=Counter();prev=None;parent=None;old_r3=None;estimates=[]
    for b in range(5):
        path=blockfile(split,first,b);h=sha(path)
        assert load_json(receipt(path))==dict(split=split,first=first,block=b,parent=parent,sha256=h)
        parent=h
        data=read_group(path)
        # Reproduce all confirmatory trajectories and a complete training/calibration group.
        if held or first==0:
            rebuilt=simulate(split,first,b,prev)
            assert digest(rebuilt)==digest(data)
            counts["held_blocks_replayed" if held else "development_calibration_blocks_replayed"]+=1
        if held and first==0:
            old_r3=r3_block(panel,first,b,old_r3)
            old={tuple(r["key"]):r for r in old_r3["rows"]}
        starts=[];block_metrics={}
        for ix,(k,r) in enumerate(zip(keys(split,first),data["rows"],strict=True)):
            i,cap,arm,j=k
            assert k==tuple(r["key"]) and cap==2
            order=case(panel,i)["order"]
            assert r["order"]=="".join(order) and r["task"]==order[b]
            t=TASKS.index(r["task"]);ctx=context(panel,i);cue=visible_cue(ctx[1][t,0])
            prev_row=prev["rows"][ix] if prev else None
            m=Member.restore(prev_row["member"]) if prev else newborn(panel,k)
            cards=Cards(prev_row["cards"]) if prev else Cards()
            assert r["start"]==digest([m.snapshot(),cards.snapshot()])
            if prev_row:
                assert r["start"]==prev_row["end"] and all(r["anchors"][s]==v for s,v in prev_row["anchors"].items())
            ev=r["events"][0]
            assert ev["entry"] and ev["e"]==0 and cards.last!=cue and ev["cue"]==list(cue)
            assert ev["before"]==physical(m)
            natural=profile(m,ctx)
            for s,q in ev["q0"].items():
                assert abs(q-natural.accuracy[TASKS.index(s)])<1e-10
            menu=options(m,cue,"reusar",None)
            assert [op.record() for op in menu]==ev["menu"]
            assert ev["x"]==([features(m,cards,cue,op,True) for op in menu] if m.body.heads[0].cold else [])
            old_common=[q.common.copy() for q in m.body.heads]
            raw_cold=[dict(q.cold) for q in m.body.heads]
            apply(m,cue,menu[ev["selected"]])
            assert physical(m)==ev["after"] and m.age==96*b
            for g,orig,stored in zip(m.body.heads,old_common,raw_cold,strict=True):
                np.testing.assert_array_equal(g.common,orig)
                if ev["choice"]=="reactivar":
                    op=menu[ev["selected"]]
                    assert g.live[op.source].tobytes()==stored[op.source]
            start=profile(m,ctx);starts.append(prof_hash(start))
            terminal=Member.restore(r["member"]);v=profile(terminal,ctx)
            tc=Cards(r["cards"])
            assert r["end"]==digest([terminal.snapshot(),tc.snapshot()])
            assert terminal.age==(b+1)*96 and terminal.identity==str(seed(panel,i,j,"nacer"))
            head=terminal.body.heads[0]
            assert len(tc.rows)<=3 and set(tc.rows)<=(set(head.live)|set(head.cold))
            assert all(len(x)<=2 for x in tc.rows.values())
            for hh in terminal.body.heads:
                hh.check()
                assert hh.capacity==2 and hh.routes==head.routes and hh.live.keys()==head.live.keys() and hh.cold.keys()==head.cold.keys()
            assert len(terminal.router.prototypes)<=2
            expected=([0] if b==0 else [0,4,20,36,52,68,84])
            assert [e["e"] for e in r["events"]]==expected
            for e in r["events"]:
                men=[Option(*w) for w in e["menu"]]
                if not e["entry"]:
                    assert e["legacy"]==IntegratedController.load().choose(np.asarray(e["r3_sensors"]))
                assert e["before"]["active"]==e["after"]["active"]==32
                if e["before"]["cold"]:
                    assert all(len(x)==len(FEATURES) for x in e["x"])
                cfg=frozen_config() if held else arm if arm in CONFIGS else "equilibrio"
                pick=choice(arm,men,e["x"],e["legacy"],e["entry"],cfg,(split,i,j,b*96+e["e"],e["entry"]))
                assert pick==e["selected"] and e["choice"]==men[pick].kind
                if e["choice"]=="reusar":
                    assert e["q0"]==e["q1"] and e["before"]==e["after"]
                if e["choice"]=="reactivar":
                    op=men[pick]
                    assert set(e["after"]["cold"])=={op.victim} and set(e["before"]["cold"])=={op.source}
                    assert set(e["after"]["live"])==(set(e["before"]["live"])-{op.victim})|{op.source}
                if split=="desarrollo" and e["before"]["cold"]:
                    assert len(e["targets"])==len(men) and e["targets"][0]==[0.]*5
                    counts["training_alternatives"]+=len(men)-1
                    counts["training_twin_games"]+=len(men)*ROLL
                else:
                    assert "targets" not in e
                if held:
                    counts["policy_decisions"]+=1
            for s,curve in r["curves"].items():
                u=TASKS.index(s)
                assert len(curve)==97 and abs(curve[0]-start.accuracy[u])<1e-10 and abs(curve[-1]-v.accuracy[u])<1e-10
                if held:
                    ex=r["exams"][s]
                    assert ex[0]==exam(panel,k,start,b,0,u) and ex[-1]==exam(panel,k,v,b,HORIZON,u)
                    assert all(z["games"]==2*PAIRS and z["trials"]==80*PAIRS for z in ex)
                    counts["independent_refrozen_skill_exams"]+=2
                    counts["frozen_games"]+=sum(z["games"] for z in ex)
            assert r["end"]==digest([terminal.snapshot(),tc.snapshot()])
            if held:
                counts["held_checkpoints"]+=1;counts["held_practice_games"]+=96
                if b>=3:
                    assert len(r["fresh"])==97 and r["fresh"][0]==25.
                    counts["held_newborn_games"]+=96
                    name=r["task"];ref=r["anchors"][name]["score"];curve=r["curves"][name]
                    block_metrics[k]=dict(q=curve[0],original=ref,master=ref>=75,when=until(curve,ref-3),
                                          final=np.mean([x[-1] for x in r["curves"].values()]).item())
                if first==0 and arm=="r3":
                    original=old[i,2,"integrado",j]
                    assert all((r["member"]==original["checkpoint"],r["curves"]==original["curves"],
                                r["exams"]==original["exams"],r["peers"]==original["peers"],r["fresh"]==original["fresh_curve"]))
                    counts["historical_parity_checkpoints"]+=1
        assert all(row["peers"][0]==starts[ix^1] for ix,row in enumerate(data["rows"]))
        if held and b>=3:
            for i in range(first,first+GROUP):
                for j in (0,1):
                    d=block_metrics[i,2,"selectivo",j];r=block_metrics[i,2,"r3",j]
                    estimates.append((i,b,d,r))
        prev=data
    return dict(counts=dict(counts),estimates=estimates)

def supplement_group(job):
    p,i=job;prev=None;parent=None;n_wakes=0;replayed=0
    for b in range(5):
        path=blockfile(p,i,b);h=sha(path)
        assert load_json(receipt(path))==dict(split=p,first=i,block=b,parent=parent,sha256=h)
        data=read_group(path)
        if i==0:
            assert digest(victims.simulate(p,i,b,prev))==digest(data)
            replayed+=1
        for ix,r in enumerate(data["rows"]):
            if prev:
                assert r["start"]==prev["rows"][ix]["end"]
            assert r["end"]==digest([r["member"],r["cards"]])
            if r["key"][2]=="aprendida":
                assert all(len(w["twin"])==5 and w["picked"]==w["learned"] and w["alternative"]!=w["picked"] for w in r["wakes"])
                n_wakes+=len(r["wakes"])
        prev=data;parent=h
    return replayed,n_wakes

def verify_adapter(job):
    from controller_r4 import AccessController
    from cues_r3 import practice_input,train_matches
    p,first,arm,victim=job
    panel=world(p);ks=[(first,2,arm,j) for j in (0,1)]
    duo=[AccessController(newborn(panel,k),victim=victim) for k in ks]
    ctx=context(panel,first);order=case(panel,first)["order"]
    verified=0
    for b,name in enumerate(order):
        t=TASKS.index(name)
        for e in range(HORIZON):
            for k,a in zip(ks,duo,strict=True):
                arrows=practice_input(panel,first,k[3],b,e)[0]
                a.begin(ctx[1][t,arrows[0]])
            views=[profile(a.member,ctx) for a in duo]
            if e%8==0:
                peers=views[::-1]
            for a,tr in zip(duo,train_matches(panel,ks,views,peers,b,e,[t,t]),strict=True):
                a.finish(tr)
        records=read_group(blockfile(p,first-first%GROUP,b))["rows"]
        for k,a in zip(ks,duo,strict=True):
            r=next(r for r in records if r["key"]==list(k))
            assert digest([a.member.snapshot(),a.cards.snapshot()])==r["end"]
            verified+=1
        duo=[AccessController.restore(a.snapshot()) for a in duo]
    return verified

def audit(workers):
    from design_r3 import verify as verify_r3
    from design_r2 import verify as verify_r2
    orig=R3.parent/"phase7_2_r2/artifacts"
    verify_r3(R3/"artifacts/cierre.json");verify_r3(R3/"artifacts/registro_sello.json")
    verify_r2(orig/"cierre.json");verify_r2(orig/"integrado_congelado_sello.json")
    for name in ("registro","desarrollo","modelo","calibracion","congelado",*HELD):
        verify(OUT/(name+"_sello.json"))
    verify(OUT/"victimas_registro_sello.json");verify(OUT/"victimas_cierre.json")
    jobs=[(p,i) for p in ("desarrollo","calibracion",*HELD) for i in range(0,SIZES[p],GROUP)]
    outs=parallel(check_group,jobs,workers)
    cnt=sum((Counter(x["counts"]) for x in outs),Counter())
    assert cnt["training_alternatives"]==load_json(OUT/"ajuste.json")["rows"]
    result=load_json(OUT/"resultados.json")
    for p in HELD:
        assert sorted(Counter(tuple(case(world(p),i)["order"]) for i in range(128)).values())==[32]*4
        estimates=[v for job,out in zip(jobs,outs,strict=True) if job[0]==p for v in out["estimates"]]
        draws=np.random.default_rng(seed("r4-intervalos",p)).integers(128,size=(10000,128))
        for field in ("arrival","final","immediate","saved"):
            num=np.zeros(128);den=np.zeros(128)
            for i,b,d,r in estimates:
                if field=="arrival":
                    x=d["q"]-r["q"]
                elif field=="final":
                    if b!=4:
                        continue
                    x=d["final"]-r["final"]
                else:
                    if not (d["master"] and r["master"]):
                        continue
                    x=100*(int(d["when"]==0)-int(r["when"]==0)) if field=="immediate" else (
                        (96 if r["when"] is None else r["when"])-(96 if d["when"] is None else d["when"]))
                num[i]+=x;den[i]+=1
            np.testing.assert_allclose(interval_ratio(num,den,draws),result[p]["paired"]["r3"][field],atol=1e-9)
    jobs2=[(p,i) for p in victims.PANELS for i in range(0,victims.N,GROUP)]
    extra=parallel(supplement_group,jobs2,workers)
    sup=load_json(OUT/"victimas_resultado.json")
    assert sum(v[1] for v in extra)==sum(sup[p]["twins"]["n"] for p in victims.PANELS)
    deployments=[(p,i,"selectivo","aprendida") for p in HELD for i in (0,3)]+[(p,i,"responde","responde") for p in victims.PANELS for i in (0,3)]
    adapter=sum(parallel(verify_adapter,deployments,workers))
    cert=dict(verified=True,public_adapter_checkpoints=adapter,independent_primary_intervals=8,extra_blocks_replayed=sum(r[0] for r in extra),
              extra_wake_twins=sum(r[1] for r in extra),extra_leagues=len(jobs2)*GROUP,**cnt)
    save_json(OUT/"auditoria.json",cert)
    products=[ROOT/f for f in ("README.md","RESULTS.md","audit_r4.py","test_r4.py","narrative_r4.py","report_r4.py","controller_r4.py")]
    products.extend(OUT/p for p in ("registro_sello.json","modelo_sello.json","congelado_sello.json","principal_sello.json",
                                    "replica_sello.json","resultados.json","auditoria.json","victimas_cierre.json","retorno_y_coste.png"))
    seal(OUT/"cierre.json",products)
    verify(OUT/"cierre.json")
    print("Auditoría completada",cert,flush=True)
