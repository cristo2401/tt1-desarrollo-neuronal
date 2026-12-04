"""Reconstrucción independiente de puntuaciones, selección, cadenas y reanudación."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from base72 import digest, load_json, sha
from birth80 import Child, MARGIN, RATE, decode, nacer
from design_r2 import read_group
from diseno81 import ARMS, BANKS, CUTS, GENERATIONS, HERE, OUT, RUNS, SIZE, commit, founder, world
from evolucion81 import generation_file, populate, sample_slots
from exterior81 import catalogue, verify_frozen
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase4.lineage.genealogy import Genealogy
from vida81 import block_run, exams_inputs


def audit_pedigree(design):
    all_hashes = {}
    for run in RUNS:
        common = None
        for arm in ARMS:
            prev, previous_sha = None, None
            genealogy = Genealogy()
            genealogy.register(founder(run),arm)
            for g in range(GENERATIONS):
                p = generation_file(run,arm,g)
                r = load_json(p)
                assert r["parent_sha"]==previous_sha and r["registry"]==sha(OUT/"registro_evolucion.json")
                assert r["sample"]==sample_slots(run,g)
                genomes,mutations = populate(run,arm,g,prev)
                assert digest([v.to_dict() for v in genomes])==digest(r["genomes"]) and digest(mutations)==digest(r["mutations"])
                if g==0:
                    hashes = [v.genome_hash for v in genomes]
                    common = hashes if common is None else common
                    assert common==hashes
                for j,v in enumerate(genomes):
                    genealogy.register(v,arm)
                    assert -1 <= v.values[RATE] <=1 and -1<=v.values[MARGIN]<=1
                    if arm=="solo_tasa":
                        assert v.values[MARGIN]==0.
                    rs=[r["banks"][b]["entries"][j] for b in BANKS]
                    m=r["metrics"][j]
                    assert m["auc"]==np.mean([z["auc"] for z in rs])
                    assert m["terminal"]==np.mean([z["terminal"] for z in rs])
                    loss=sum(max(0,design["floors"][b]-z["retention"]) for b,z in zip(BANKS,rs,strict=True))
                    assert m["deficit"]==loss and m["eligible"]==(loss==0)
                if arm=="deriva":
                    independent=sorted(range(SIZE),key=lambda j:r["metrics"][j]["tiebreak"])
                else:
                    obj="terminal" if arm=="terminal" else "auc"
                    independent=sorted(range(SIZE),key=lambda j:(not r["metrics"][j]["eligible"],
                        r["metrics"][j]["deficit"],-r["metrics"][j][obj],r["metrics"][j]["tiebreak"]))
                assert independent==r["ranking"] and independent[:2]==r["parents"]
                prev,previous_sha=r,sha(p)
            end=load_json(p.parent/"genealogia.json")
            assert digest(end["pedigree"])==digest(genealogy.state_dict()) and end["last"]==previous_sha
            all_hashes[f"{run}/{arm}"]=previous_sha
    return all_hashes


def groups(cal, outside, manifest):
    jobs=[]
    for run in RUNS:
        for b in BANKS:
            for variant in (("original","parcial") if b=="flechas" else ("original",)):
                result=cal["rows"][f"{run}/{b}/{variant}"]
                path=OUT/"calibracion"/str(run)/b/variant
                # El contrato de calibración registra las sondas. Las recuperamos y comprobamos los loci.
                genomes=[r["checkpoint"]["genome"] for r in read_group(path/"b0.json.gz")["rows"]]
                assert [TypedGenome.from_dict(d).values[MARGIN] for d in genomes]==([0,0,-1,1] if len(genomes)==4 else [0,0])
                jobs.append(("calibracion",path,world("calibracion",run,0,b),variant,genomes,[True,False]+[True]*(len(genomes)-2),cal["registry"],result))
        for arm in ARMS:
            for g in range(GENERATIONS):
                path=generation_file(run,arm,g)
                r=load_json(path)
                for b in BANKS:
                    jobs.append(("seleccion",path.parent/f"g{g}"/b,world("seleccion",run,g,b),cal["mode"] if b=="flechas" else "original",
                                 r["genomes"],[True]*SIZE,r["registry"],r["banks"][b]))
        catalogue_record=outside["catalogues"][run]
        assert digest(catalogue(run))==digest(catalogue_record)
        subjects=catalogue_record["subjects"]
        for b in BANKS:
            for mirror in (0,1):
                for i in range(0,len(subjects),outside["chunk"]):
                    chunk=subjects[i:i+outside["chunk"]]
                    home=OUT/"exterior"/f"r{run}"/b/f"orden{mirror}"/f"lote{i//outside['chunk']:02}"
                    path=home/"medidas.json"
                    assert sha(path)==manifest["files"][str(path.relative_to(OUT))]
                    summary=load_json(path)
                    assert summary["ids"]==[s["id"] for s in chunk]
                    jobs.append(("exterior",home,world("exterior",run,0,b,mirror),cal["mode"] if b=="flechas" else "original",
                                 [s["genome"] for s in chunk],[s["active"] for s in chunk],manifest["catalogue"],summary))
    return jobs


def audit_group(job):
    stage, home, w, variant, raw, active, stamp, report=job
    assert digest(w.__dict__)==digest(report["world"])
    genes=[TypedGenome.from_dict(p) for p in raw]
    expected=digest(dict(world=w.__dict__,variant=variant,genomes=[g.to_dict() for g in genes],plastic=active,registry=stamp))
    assert report["contract"]==expected
    starts=[digest(nacer(g,w.birth_seed).sealed()) for g in genes]
    birth=starts.copy()
    total=Counter(groups=1,lives=len(genes),plastic=sum(active),frozen=len(genes)-sum(active))
    parent=None
    auc_weights=np.diff(CUTS)/192.
    integrals=[[] for g in genes]
    events=[Counter() for g in genes]
    moves=[[] for g in genes]
    for b in range(5):
        p=home/f"b{b}.json.gz"
        rec=load_json(home/f"b{b}.recibo.json")
        assert (rec["sha"],rec["parent"],rec["contract"])==(sha(p),parent,expected)
        body=read_group(p)
        assert body["task"]==w.order[b] and body["block"]==b
        parent=rec["sha"]
        total["cpu"]+=rec["cpu"]
        total["rss_max"]=max(total["rss_max"],rec["rss"])
        total["blocks"]+=1
        assert len(body["rows"])==len(genes)
        for j,(r,g,live,summary) in enumerate(zip(body["rows"],genes,active,report["entries"],strict=True)):
            cp=r["checkpoint"]
            assert r["start"]==starts[j] and digest(cp)==r["end"]
            starts[j]=r["end"]
            if not live:
                assert starts[j]==birth[j]
            ph=cp["phenotype"]
            rules=decode(g)
            assert ph["pending"] is None and cp["genome"]["genome_hash"]==g.genome_hash
            assert cp["expressed"]==dict(rate=rules.rate,margin=rules.margin)
            assert cp["birth_seed"]==w.birth_seed and ph["member"]["age"]==(96*(b+1) if live else 0)
            assert ph["member"]["seen"]==40*ph["member"]["age"] and r["stored"]<=64
            total["checkpoints"]+=1
            total["practice"]+=96
            scores=[]
            final={}
            events[j].update(r["events"])
            moves[j].append(r["practice_sha"])
            for x in r["exams"]:
                if w.bank=="flechas":
                    rivals=exams_inputs(w,b,x["cut"],x["task"],variant)[3]
                    differences=np.array(x["hits"])[None]-rivals
                else:
                    differences=np.asarray(x["margins"])[None]
                pts=(np.sign(differences)+1)*50
                assert x["score"]==pts.mean()
                assert x["seats"]==[pts[:,s::2].mean() for s in (0,1)]
                assert pts.shape[1]==16
                total["matches"]+=16
                if w.bank=="morpho":
                    total["scout_steps"]+=16*8
                else:
                    total["extra_payoffs"]+=16*4
                    assert x["levels"]==pts.mean(1).tolist()
                if x["task"]==w.order[b]:
                    scores.append(x["score"])
                if x["cut"]==96:
                    final[x["task"]]=x["score"]
            assert scores==summary["curves"][b]
            y=np.array(scores)
            integrals[j].append(float(((y[1:]+y[:-1])*auc_weights).sum()))
            if b==4:
                assert summary["final"]==[final[t] for t in range(3)]
                assert summary["terminal"]==np.mean(list(final.values()))
                assert summary["retention"]==np.mean([v for t,v in final.items() if t!=w.order[b]])
            if w.bank=="morpho":
                total["scout_steps"]+=96*8
    assert parent==report["chain"]
    for j,summary in enumerate(report["entries"]):
        assert abs(np.mean(integrals[j])-summary["auc"])<1e-10 and summary["action_sha"]==digest(moves[j])
        assert dict(events[j])==summary["events"]
    return stage, dict(total)


def audit():
    from calibrar81 import registration as prior_registration
    from evolucion81 import registration
    prior_registration()
    cal=load_json(OUT/"calibracion.json")
    stamp=registration(cal)
    assert load_json(OUT/"linajes_sellados.json")["registry"]==stamp
    outside=load_json(OUT/"registro_exterior.json")
    manifest=load_json(OUT/"exterior_sellado.json")
    assert outside["lineages"]==verify_frozen() and manifest["catalogue"]==sha(OUT/"registro_exterior.json")
    genealogies=audit_pedigree(load_json(OUT/"registro_evolucion.json"))
    counts={}
    jobs=groups(cal,outside,manifest)
    assert len(manifest["files"])==sum(job[0]=="exterior" for job in jobs)
    with ProcessPoolExecutor(max_workers=10) as pool:
        for stage,x in pool.map(audit_group,jobs,chunksize=3):
            d=counts.setdefault(stage,Counter())
            peak=max(d.get("rss_max",0.),x.pop("rss_max"))
            d.update(x)
            d["rss_max"]=peak
    assert counts["seleccion"]["lives"]==1920 and counts["seleccion"]["practice"]==921600
    replay=[]
    for bank in BANKS:
        home=generation_file(0,"curva",3).parent/"g3"/bank
        previous=read_group(home/"b2.json.gz")
        children=[Child.rehydrate(r["checkpoint"]) for r in previous["rows"]]
        new=block_run(world("seleccion",0,3,bank),cal["mode"] if bank=="flechas" else "original",3,children,[True]*SIZE)
        original=read_group(home/"b3.json.gz")
        assert digest(new)==digest(original)
        replay.append(dict(bank=bank,block=3,checkpoint=digest(new),slots=len(children)))
    result=dict(verified=True,counts={s:dict(v) for s,v in counts.items()},replay=replay,pedigrees=genealogies,
                frozen=sha(OUT/"linajes_sellados.json"),external=sha(OUT/"exterior_sellado.json"))
    commit(OUT/"auditoria.json",result)
    print(f"Auditoría · {len(jobs)} cadenas · {sum(c['checkpoints'] for c in counts.values())} estados verificados",flush=True)
