"""Replay logged interventions, refreeze endpoints, regenerate selected whole leagues."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from design_r1 import (ROOT,OUT,CUTS,GROUP,PANELS,GAMES,TWINS,LEAGUE_ARMS,path,digest,seal,sha,verify,
                       load_json,save_json,parallel)
from development_r1 import PlayerR1,physical,proposal,features,commit
from trigger_r1 import Frozen
from trials_r1 import evaluate

def replay_group(job):
    kind,game,panel,first=job
    data=load_json(path(*job))
    f=Frozen(load_json(OUT/"controlador.json"))
    arms=TWINS if kind=="gemelos" else LEAGUE_ARMS
    if kind=="ligas":
        assert data["controller_sha"]==digest(f.spec)
    keys,end,ident=[],[],[]
    events=0
    for row in data["rows"]:
        identity=row["pre"]["identity"]
        ident.append(identity)
        assert digest(row["pre"])==row["pre_sha"]
        t={k:np.array(v) for k,v in row["trace"].items()}
        m=PlayerR1.restore(row["pre"])
        rev=proposal(m,t)
        x=features(m,t,rev)
        assert np.array_equal(x,row["features"])
        for a in arms:
            act=row["actions"][a]
            ledger=act["events"]
            expected=(f.choose(x) if a=="aprendido" else a)
            twin=m.clone()
            assert digest(commit(twin,t,rev,expected))==digest(ledger[0])
            assert len(ledger)==(4 if kind=="ligas" else 1)
            if a=="aprendido":
                assert all(f.choose(v["features"])==v["choice"] for v in ledger[1:])
            assert act["matched_episodes"]==64 and len(act["scores"])==len(CUTS)
            assert act["costs"][0]==physical(twin)
            assert 0<=act["reference_sum"]<=16*64 and 32*64<=act["body_sum"]<=64*64
            last=PlayerR1.restore(act["end"])
            assert last.age==m.age+64 and last.identity==identity and physical(last)==act["costs"][-1]
            assert last.new_source<0 and last.reference.shape==(8,2) and not last.reference.any()
            for head in last.body.heads:
                head.check()
            end.append(last)
            keys.append((row["league"],row["member"]))
            events+=len(ledger)
        if kind=="gemelos":
            constructive=[row["actions"][a]["events"][0] for a in ("brusca","copia","gradual","reconectar")]
            assert len(set((e["source"],e["victim"],e["removal"]) for e in constructive))==1
            assert all(e["site_tv"]==0. for e in constructive[1:])
    evals=evaluate(game,panel,keys,end,kind+"_juicio")
    expected=[r["actions"][a]["scores"][-1] for r in data["rows"] for a in arms]
    assert np.array_equal(evals,expected)
    return ident,events,len(end)

def regenerate(job):
    import trials_r1
    saved=load_json(path(*job))["rows"]
    original=trials_r1.path
    try:
        with TemporaryDirectory(prefix="tt1-r1-replay-") as tmp:
            out=Path(tmp)/"grupo.json"
            trials_r1.path=lambda *args:out
            trials_r1.study(job)
            assert digest(saved)==digest(load_json(out)["rows"])
    finally:
        trials_r1.path=original
    return len(saved)

def audit_diagnostic(job):
    from diagnostic_r1 import ARMS, initial_probability
    panel,first=job
    rows=load_json(OUT/"diagnostico"/panel/f"{first:03d}.json")["rows"]
    keys,players,ident=[],[],[]
    for row in rows:
        assert digest(row["before"])==row["before_sha"]
        ident.append(row["before"]["identity"])
        t={k:np.array(v) for k,v in row["trace"].items()}
        m=PlayerR1.restore(row["before"])
        rev=proposal(m,t)
        for a in ARMS:
            v=m.clone()
            ledger=commit(v,t,rev,"brusca" if a=="uniforme" else a)
            if a=="uniforme":
                for h in v.body.heads:
                    h.live[ledger["source"]]=-h.common.copy()
            assert np.array_equal(initial_probability(v),row["arms"][a]["prob"])
            assert ledger["after"]==row["arms"][a]["event"]["after"]
            if a!="reusar":
                assert bool(ledger["lost_resident"])==(row["cap"]==1)
            keys.append((row["league"],row["member"]))
            players.append(PlayerR1.restore(row["arms"][a]["end"]))
    actual=evaluate("consigna",panel,keys,players,"juez")
    assert np.array_equal(actual,[r["arms"][a]["scores"][-1] for r in rows for a in ARMS])
    return ident,len(players)

def compare_revisions():
    from campaign_r1 import jobs
    from diagnostic_r1 import PANELS as D_PANELS, N
    archive=ROOT/"historico_checkpoint_v1"
    for name in ("protocolo_sello","controlador_sello","evaluacion_sello","diagnostico_registro","diagnostico_sello"):
        previous=load_json(archive/"artifacts"/(name+".json"))
        for filename,h in previous["files"].items():
            old_file=archive/filename
            if not old_file.exists():
                old_file=ROOT/filename
            if sha(old_file)!=h:
                raise ValueError(f"falló la verificación histórica de {filename}")
    all_trials=jobs("gemelos",tuple(PANELS))+jobs("ligas",("principal","replica"))
    files=[(path(*j),"pre","pre_sha") for j in all_trials]
    files.extend((OUT/"diagnostico"/p/f"{i:03d}.json","before","before_sha") for p in D_PANELS for i in range(0,N,GROUP))
    counters=Counter()
    for dest,pre,pre_sha in files:
        new=load_json(dest)["rows"]
        old=load_json(archive/dest.relative_to(ROOT))["rows"]
        for a,b in zip(new,old,strict=True):
            state_a,state_b=a.pop(pre),b.pop(pre)
            assert digest(state_a)==a.pop(pre_sha) and digest(state_b)==b.pop(pre_sha)
            mem_a,mem_b=state_a.pop("memory"),state_b.pop("memory")
            assert state_a==state_b
            counters["capturas_previas"]+=1
            counters["reservorios_previos_corregidos"]+=int(mem_a!=mem_b)
            assert a==b
            counters["trayectorias_y_gemelos_iguales"]+=len(a.get("actions",a.get("arms")))
    for f in ("controlador.json","calibracion.json","diagnostico_resultado.json"):
        assert load_json(OUT/f)==load_json(archive/"artifacts"/f)
    out=dict(**counters,controlador_identico=True,diagnostico_identico=True,all_outcomes_equal=True)
    target=OUT/"cotejo_revision.json"
    if target.exists():
        assert load_json(target)==out
    else:
        save_json(target,out)
    return out

def audit_all():
    from campaign_r1 import jobs
    from diagnostic_r1 import PANELS as D_PANELS,N
    from risk53 import policy
    policy()
    for key in ("protocolo","controlador","evaluacion","diagnostico"):
        verify(OUT/(key+"_sello.json"))
    verify(OUT/"diagnostico_registro.json")
    held=[*jobs("gemelos",("principal","replica")),*jobs("ligas",("principal","replica"))]
    main=parallel(replay_group,held,16)
    sample=[j for j in held if j[-1]==0]
    regenerated=parallel(regenerate,sample,8)
    diag=parallel(audit_diagnostic,[(p,i) for p in D_PANELS for i in range(0,N,GROUP)],16)
    ids=[i for v,_,_ in main for i in v]+[i for v,_ in diag for i in v]
    dev=[r["pre"]["identity"] for j in jobs("gemelos",("desarrollo","seleccion")) for r in load_json(path(*j))["rows"]]
    assert len(dev+ids)==len(set(dev+ids))
    obj=dict(unique_births=len(dev+ids),held_primary_members=sum(len(v) for v,_,_ in main),
             audited_primary_events=sum(e for _,e,_ in main),refrozen_primary_endpoints=sum(c for _,_,c in main),
             regenerated_groups=len(sample),regenerated_members=sum(regenerated),
             refrozen_diagnostic_endpoints=sum(n for _,n in diag),verified=True)
    obj["revision"]=compare_revisions()
    out=OUT/"auditoria.json"
    if out.exists():
        if load_json(out)!=obj:
            raise ValueError("el resultado de la auditoría cambió")
    else:
        save_json(out,obj)
    return obj
