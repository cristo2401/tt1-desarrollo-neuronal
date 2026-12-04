"""Independent checkpoint, transaction, frozen-evaluation and paired-interval checks."""
from collections import Counter
import numpy as np
from cues_r3 import context,exam,prof_hash,profile,read_branch
from design_r3 import (N,GROUP,HORIZON,PAIRS,PANELS,TASKS,CUTS,OUT,ROOT,R2,case,seed,sha,digest,
                       keys,read_group,blockfile,receipt,load_json,save_json,verify,seal,parallel)
from design_r2 import verify as verify_r2
from endpoints_r3 import interval_ratio
from integration_r2 import IntegratedController
from league_r3 import newborn,simulate_block
from player_r2 import Member


def check_group(job):
    panel,first=job
    ks=keys(first)
    prev=None
    parent=None
    counts=Counter()
    fresh_boards=set()
    practice_boards=set()
    for b in range(5):
        path=blockfile(panel,first,b)
        rec=read_group(path)
        current_sha=sha(path)
        assert load_json(receipt(path))==dict(panel=panel,first=first,block=b,parent=parent,sha256=current_sha)
        parent=current_sha
        assert (rec["panel"],rec["first"],rec["block"])==(panel,first,b)
        if first==0:
            rebuilt=simulate_block(panel,first,b,prev)
            assert digest(rebuilt)==digest(rec)
            counts["replayed_blocks"]+=1
        starting=[]
        for idx,k in enumerate(ks):
            m=Member.restore(prev["rows"][idx]["checkpoint"]) if prev else newborn(panel,k)
            starting.append(profile(m,context(panel,k[0])))
        for idx,(k,r) in enumerate(zip(ks,rec["rows"],strict=True)):
            league,cap,arm,j=k
            order=case(panel,league)["order"]
            seen=[TASKS.index(t) for t in dict.fromkeys(order[:b+1])]
            t=TASKS.index(order[b])
            ctx=context(panel,league)
            assert r["key"]==list(k) and r["task"]==order[b] and r["order"]=="".join(order)
            assert set(r["curves"])==set(order[:b+1])==set(r["exams"])==set(r["anchors"])
            assert all(len(v)==97 and all(0<=x<=100+1e-10 for x in v) for v in r["curves"].values())
            assert r["start_sha"]==(prev["rows"][idx]["end_sha"] if prev else digest(newborn(panel,k).snapshot()))
            assert r["peers"][0]==prof_hash(starting[idx^1])
            assert len(r["peers"])==12
            counts["changing_rivals"]+=int(len(set(r["peers"]))>1)
            assert r["start_age"]==b*HORIZON
            m=Member.restore(r["checkpoint"]);v=profile(m,ctx)
            pre_hash=digest(m.snapshot())
            assert m.age==(b+1)*HORIZON and m.identity==str(seed(panel,league,j,"nacer"))
            assert pre_hash==r["end_sha"]==digest(r["checkpoint"])
            head=m.body.heads[0]
            for h in m.body.heads:
                h.check()
                assert h.capacity==cap and h.live.keys()==head.live.keys() and h.cold.keys()==head.cold.keys() and h.routes==head.routes
            assert len(m.router.prototypes)<=2
            assert len(m.anchor_inputs)==64
            for s in seen:
                name=TASKS[s]
                curves=r["curves"][name]
                assert abs(curves[0]-starting[idx].accuracy[s])<1e-10 and abs(curves[-1]-v.accuracy[s])<1e-10
                if b and name in prev["rows"][idx]["anchors"]:
                    assert prev["rows"][idx]["anchors"][name]==r["anchors"][name]
                assert r["branch"][name]["96"]==read_branch(m,v,ctx,s,r["anchors"][name],seen,r["lineage"])
                for d in r["branch"][name].values():
                    assert abs(d["common_effect"]+d["local_route_effect"]-d["natural"]+d["restored_both"])<1e-9
                assert len(r["exams"][name])==len(CUTS)
                for cut_idx,view in ((0,starting[idx]),(-1,v)):
                    assert r["exams"][name][cut_idx]==exam(panel,k,view,b,CUTS[cut_idx],s)
                    counts["refrozen_skill_exams"]+=1
                for entry in r["exams"][name]:
                    assert entry["games"]==2*PAIRS and entry["trials"]==80*PAIRS
                    counts["frozen_games"]+=entry["games"]
                if idx%8==0:
                    for cut in CUTS:
                        for pair in range(PAIRS):
                            key=seed(panel,league,"examen",b,cut,s,pair)
                            assert key not in fresh_boards
                            fresh_boards.add(key)
            assert pre_hash==digest(m.snapshot())
            if idx%8==0:
                for episode_pair in range(HORIZON//2):
                    key=seed(panel,league,"practica",b,episode_pair)
                    assert key not in practice_boards
                    practice_boards.add(key)
            if b==0:
                assert not r["events"] and r["education"]["choice"]=="solo_ruta"
                assert r["curves"]==rec["rows"][idx//8*8+j]["curves"]
            else:
                assert [e["episode"] for e in r["events"]]==[4,20,36,52,68,84]
                for e in r["events"]:
                    action=IntegratedController.load().choose(np.array(e["sensors"])) if arm=="integrado" else "reusar"
                    assert e["choice"]==action and e["after"]["active"]==32
                    counts["policy_decisions" if arm=="integrado" else "control_decisions"]+=1
                    if action=="reusar":
                        assert e["q_before"]==e["q_after"] and e["before"]==e["after"]
                    if action=="copia":
                        assert r["lineage"][str(e["source"])]==e["prior_source"]
            if b>=3:
                assert len(r["fresh_curve"])==97 and abs(r["fresh_curve"][0]-25)<1e-10
                assert r["fresh_exams"]["0"]==exam(panel,k,profile(newborn(panel,k),ctx),b,0,t)
                counts["fresh_practice"]+=HORIZON
                counts["fresh_frozen_games"]+=sum(e["games"] for e in r["fresh_exams"].values())
            else:
                assert r["fresh_curve"]==[] and r["fresh_exams"]=={}
            counts["checkpoints"]+=1
            counts["league_practice"]+=HORIZON
        prev=rec
    assert not fresh_boards & practice_boards
    return dict(counts=dict(counts),sha=parent)


def audit(workers):
    verify(OUT/"registro_sello.json")
    old=R2/"artifacts"
    verify_r2(old/"cierre.json")
    verify_r2(old/"integracion_sello.json")
    verify_r2(old/"integrado_congelado_sello.json")
    assert load_json(old/"integracion_auditoria.json")["verified"]
    result=load_json(OUT/"resultados.json")
    jobs=[(p,i) for p in PANELS for i in range(0,N,GROUP)]
    outputs=parallel(check_group,jobs,workers)
    counters=sum((Counter(v["counts"]) for v in outputs),Counter())
    # Reconstruct a primary confidence interval directly from raw frozen policies with a second implementation.
    for p in PANELS:
        for order,n in Counter("".join(case(p,i)["order"]) for i in range(N)).items():
            assert n==32 and result[p]["arms"]["2_integrado"]["matrices"][order]["leagues"]==32
        a=np.zeros(N);n=np.zeros(N)
        for i in range(0,N,GROUP):
            raw=read_group(blockfile(p,i,4))["rows"]
            for r in raw:
                league,cap,arm,_=r["key"]
                if cap==2:
                    val=np.mean([r["curves"][s][-1] for s in TASKS])
                    a[league]+=val if arm=="integrado" else -val
                    n[league]+=.5
        boot=np.random.default_rng(seed(p,"intervalos")).integers(N,size=(10000,N))
        np.testing.assert_allclose(interval_ratio(a,n,boot),result[p]["paired"]["2"]["final_mean"],atol=1e-9)
    assert counters["checkpoints"]==len(PANELS)*N*2*2*2*5
    chains=dict(zip((f"{p}/{i:03d}" for p,i in jobs),(v["sha"] for v in outputs),strict=True))
    findings=dict(verified=True,groups=len(jobs),terminal_chains=chains,replicated_intervals=2,**counters)
    save_json(OUT/"auditoria.json",findings)
    products=[OUT/p for p in ("registro_sello.json","resultados.json","auditoria.json","retencion_y_recuperacion.png")]
    products.extend(ROOT/p for p in ("RESULTS.md","README.md","analysis_r3.py","audit_r3.py","report_r3.py","campaign_r3.py","test_r3.py"))
    products.extend(receipt(blockfile(p,i,b)) for p,i in jobs for b in range(5))
    seal(OUT/"cierre.json",products)
    verify(OUT/"cierre.json")
    print("Verificado",dict(counters),flush=True)
