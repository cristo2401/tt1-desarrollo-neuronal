"""Reconstrucción desde márgenes por partida, direcciones de azar y rutas de los progenitores."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.stats import spearmanr
from arena72 import ticket
from base72 import digest, load_json, sha
from birth80 import Child, decode, nacer
from design_r2 import read_group
from diseno81 import CUTS, RUNS, SIZE, commit
from diseno_arena import Cell, OUT, PANEL_REPS, practice_tickets, register, tie
from efectos_arena import CONFIRM, GLOBAL, criteria, top
from medidas_arena import FEATURES, PAIRS
from simular_arena import all_cells, contract, roster, run_block, stimuli


def audit_group(c):
    stats = load_json(c.home()/"resumen.json")
    slots = roster(c)
    stamp = sha(OUT/("registro.json" if c.panel=="diagnostico" else "diagnostico_resultado.json"))
    expected = contract(c,slots,stamp)
    assert stats["contract"]==expected and stats["slots"]==[[g.genome_hash,b,a] for g,b,a in slots]
    births = [nacer(g,seed) for g,seed,_ in slots]
    assert all(ch.member.age==0 and not ch.member.body.heads[0].cold for ch in births)
    starts = [digest(ch.sealed()) for ch in births]
    initial = starts.copy()
    count = Counter(groups=1,candidates=SIZE*2,controls=len(slots)-2*SIZE,lives=len(slots))
    areas = np.empty((len(slots),2,5))
    finals = np.empty((len(slots),2,3))
    previous = None
    for pos,(stream,task) in enumerate(zip(c.streams(),c.tasks(),strict=True)):
        home = c.home()
        rec = load_json(home/f"b{pos}.recibo.json")
        path = home/f"b{pos}.json.gz"
        assert (rec["previous"],rec["contract"],rec["sha"])==(previous,expected,sha(path))
        block = read_group(path)
        previous = rec["sha"]
        assert (block["position"],block["stream"],block["task"])==(pos,stream,task)
        assert block["inputs"]==stimuli(c.space("mapa",c.layout),c.space("accion",c.action),stream,task)[2]
        count["blocks"]+=1
        count["cpu_sec"]+=rec["cpu"]
        count["rss_mib"]=max(count["rss_mib"],rec["rss_mib"])
        for i,(row,(g,b,live)) in enumerate(zip(block["rows"],slots,strict=True)):
            snapshot = row["checkpoint"]
            assert row["start"]==starts[i] and digest(snapshot)==row["end"]
            starts[i] = row["end"]
            assert row["peak"]<=64 and row["cold"]<=1
            ph = snapshot["phenotype"]
            assert snapshot["birth_seed"]==b and snapshot["genome"]["genome_hash"]==g.genome_hash
            assert snapshot["expressed"]==dict(rate=decode(g).rate,margin=decode(g).margin)
            assert ph["pending"] is None and ph["member"]["age"]==(96*(pos+1) if live else 0)
            assert ph["member"]["seen"]==ph["member"]["age"]*40
            if not live:
                assert row["end"]==initial[i]
            count["states"]+=1
            count["practice"]+=96
            count["plastic_practice"]+=96*live
            for d,deck in enumerate(row["exams"]):
                points = []
                expected_order = [(cut,t) for cut in CUTS for t in
                                  (range(3) if pos==4 and cut==96 else (task,))]
                assert [(x["cut"],x["task"]) for x in deck]==expected_order
                for x in deck:
                    margins = np.array(x["margins"])
                    assert len(margins)==x["n"]==16 and np.isfinite(margins).all()
                    scores = 100*(margins>0)+50*(margins==0)
                    assert x["score"]==scores.mean() and x["seats"]==[scores[s::2].mean() for s in (0,1)]
                    assert x["wins"]==int((margins>0).sum()) and x["ties"]==int((margins==0).sum())
                    assert len(x["action_sha"])==64
                    if x["task"]==task:
                        points.append(scores.mean())
                    if pos==4 and x["cut"]==96:
                        finals[i,d,x["task"]]=scores.mean()
                    count["exams"]+=16
                areas[i,d,pos] = np.dot(np.add(points[1:],points[:-1]),np.diff(CUTS))/192
    assert previous==stats["chain"]
    for i in range(len(slots)):
        for d in (0,1):
            per_task = [[score for score,e in zip(areas[i,d],c.tasks(),strict=True) if e==t] for t in range(3)]
            skills=[np.mean(v) for v in per_task]
            first=[v[0] for v in per_task]
            returns=[per_task[t][1] for t in range(2)]
            ret=np.mean([finals[i,d,t] for t in range(3) if t!=c.tasks()[-1]])
            expected_row=skills+first+returns+[np.mean(areas[i,d]),np.mean(skills),ret]
            assert np.allclose(expected_row,stats["metrics"][i][d],rtol=0,atol=1e-11)
    count["scout_steps"]=(count["exams"]+count["practice"])*8
    return c.panel,dict(count)


def partition_audit():
    from auditoria_r1 import address_keys
    from diseno_r1 import STAGES, canonical
    historical=set()
    for s,p,r,i in product(STAGES,(0,1),RUNS,range(4)):
        historical.update(address_keys(canonical(s,p,r,i,"morpho")))
    seen=set()
    sizes={}
    for stage,reps in PANEL_REPS.items():
        stage_keys=set()
        for r,rep in product(RUNS,range(reps)):
            c=Cell(stage,r,rep,0,0,0)
            keys={c.birth(0),c.birth(1)}
            for stream,task in enumerate(c.tasks()):
                for component in ("juego","observacion"):
                    matrix=[[practice_tickets(c.space("mapa",m),c.space("accion",a),stream,task,component)
                             for a in (0,1)] for m in (0,1)]
                    for base,m,a,both in zip(matrix[0][0],matrix[1][0],matrix[0][1],matrix[1][1],strict=True):
                        assert base.seat==m.seat==a.seat==both.seat
                        assert base.world==a.world and m.world==both.world and base.world!=m.world
                        assert (base.actor,base.rival)==(m.actor,m.rival) and (a.actor,a.rival)==(both.actor,both.rival)
                        keys.update((base.world,m.world,base.actor,base.rival,a.actor,a.rival))
                    for d,cut in product((0,1),CUTS):
                        for t in (range(3) if stream==4 and cut==96 else (task,)):
                            for k,seat in product(range(8),(0,1)):
                                v=ticket(c.space("examen",d),0,("examen",component,stream,cut,t),k,seat)
                                keys.update((v.world,v.actor,v.rival))
            assert len(keys)==12322 and keys.isdisjoint(seen) and keys.isdisjoint(historical)
            seen.update(keys)
            stage_keys.update(keys)
        sizes[stage]=len(stage_keys)
    return dict(fresh=sizes,historical_arena=len(historical),overlap=0)


def reference_rho(a,b):
    return float(spearmanr(a,b).statistic) if np.ptp(a) and np.ptp(b) else 0.


def independent_selection(result):
    for r,record in enumerate(result["corridas"]):
        assert record["run"]==r
        # Reconstituir la población de cada panel sin pasar por el lector del análisis.
        means=[]
        for p in CONFIRM:
            per_rep=[]
            for rep in range(PANEL_REPS[p]):
                all_measurements=[]
                for m,a,o in product((0,1),repeat=3):
                    data=load_json(Cell(p,r,rep,m,a,o).home()/"resumen.json")
                    arr=np.asarray(data["metrics"][:2*SIZE]).reshape(2,SIZE,2,len(FEATURES))
                    all_measurements.extend([arr[b,:,d] for b,d in product((0,1),repeat=2)])
                per_rep.append(np.mean(all_measurements,axis=0))
            start=0 if p==CONFIRM[0] else 4
            assert np.allclose(per_rep,record["blocks"][start:start+4],rtol=0,atol=1e-10)
            means.append(np.mean(per_rep,axis=0))
        assert np.allclose(means,record["means"],rtol=0,atol=1e-10)
        stats=result["estimaciones"]
        for k,name in enumerate(FEATURES):
            assert abs(reference_rho(means[0][:,k],means[1][:,k])-stats["rho_"+name]["runs"][r])<1e-10
        for method,picks in record["parents"].items():
            for p in (0,1):
                train,test=means[p],means[1-p]
                ties=tie(CONFIRM[p],r)
                shortfall=np.maximum(0,40-train[:,-1])
                if method=="perfil":
                    def score(pair):
                        i,j=pair
                        return (shortfall[i]+shortfall[j],-sum(max(train[i,t],train[j,t]) for t in range(3))/3,
                                -(train[i,GLOBAL]+train[j,GLOBAL]),*sorted((ties[i],ties[j])))
                    selected=sorted(PAIRS,key=score)[0]
                else:
                    objective=train[:,GLOBAL] if method=="global" else train[:,:3].mean(1)
                    selected=sorted(range(SIZE),key=lambda j:(shortfall[j],-objective[j],ties[j]))[:2]
                selected=sorted(selected,key=lambda j:ties[j])
                routes=[max(selected,key=lambda j:train[j,t]) for t in range(3)]
                assert selected==picks["parents"][p] and routes==picks["assignments"][p]
                assert abs(np.mean([test[j,t] for t,j in enumerate(routes)])-picks["held_scores"][p])<1e-9
        assert sum(b["n"] for b in record["bins"])+record["source_ties"]==56
    return len(RUNS)*len(CONFIRM)*3


def audit(workers):
    from historial_arena import archive
    from presupuesto_arena import compare
    archive()
    registry=register()
    diagnosis=load_json(OUT/"diagnostico_resultado.json")
    result=load_json(OUT/"confirmacion_resultado.json")
    assert diagnosis["registry"]==registry and diagnosis["prediccion"]==top(diagnosis["estimaciones"])
    assert result["frozen"]==sha(OUT/"diagnostico_resultado.json") and result["estadistica"]==sha(OUT/"registro_estadistico.json")
    assert result["criterios"]==criteria(result["estimaciones"])
    all_jobs=[c for p in PANEL_REPS for c in all_cells(p)]
    for p in PANEL_REPS:
        seal=load_json(OUT/(p+"_sellado.json"))
        assert seal["registry"]==(registry if p=="diagnostico" else result["frozen"])
        assert seal["files"]=={str((c.home()/"resumen.json").relative_to(OUT)):sha(c.home()/"resumen.json") for c in all_cells(p)}
        if p in CONFIRM:
            assert result["panels"][p]==sha(OUT/(p+"_sellado.json"))
    counts={p:Counter() for p in PANEL_REPS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stage,d in pool.map(audit_group,all_jobs,chunksize=3):
            peak=max(counts[stage]["rss_mib"],d.pop("rss_mib"))
            counts[stage].update(d)
            counts[stage]["rss_mib"]=peak
    for name,c in counts.items():
        assert c["lives"]==len(RUNS)*PANEL_REPS[name]*(128+2)
        assert c["states"]==5*c["lives"] and c["practice"]==480*c["lives"] and c["exams"]==1504*c["lives"]
    partitions=partition_audit()
    parents=independent_selection(result)
    compare()
    replays=[]
    for name in PANEL_REPS:
        cell=Cell(name,1,1,0,0,1)
        previous=read_group(cell.home()/"b3.json.gz")
        children=[Child.rehydrate(r["checkpoint"]) for r in previous["rows"]]
        forward=run_block(cell,4,children,[live for _,_,live in roster(cell)])
        assert digest(forward)==digest(read_group(cell.home()/"b4.json.gz"))
        replays.append(dict(stage=name,position=4,hash=digest(forward),slots=len(children)))
    commit(OUT/"auditoria.json",dict(confirmed=sha(OUT/"confirmacion_resultado.json"),counts=counts,
           partitions=partitions,replays=replays,parent_selections=parents,
           budgets=sha(OUT/"presupuestos.json"),verified=True))
    print("Auditoría completa ·",sum(c["states"] for c in counts.values()),"estados",flush=True)
