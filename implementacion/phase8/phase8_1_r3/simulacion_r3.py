"""Vidas gemelas de dosis, instrumentadas sobre el mismo simulador de R2."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import resource
import time

import numpy as np
from base72 import digest, load_json, save_json, sha, worker_lock
from birth80 import Child
from design_r2 import read_group, write_group
from diseno81 import commit
from diseno_r3 import ARMS, DOSES, OUT, SHAM, genomes, trials
from medidas_arena import FEATURES
from simular_arena import run_block, summarize

METRICS=(*FEATURES,"terminal")


class ObservedChild(Child):
    """El registro sólo observa decisiones que el cuerpo ejecutó en la práctica."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.legal=[]

    def _select(self,cue,trace=None,review=None):
        event=super()._select(cue,trace,review)
        advantage=event["wake_advantage"]
        if advantage is not None:
            self.legal.append([event["age"],event["entry"],event["action"][0],float(advantage)])
        return event


def newborns(c):
    return [ObservedChild(g,c.birth()) for g in genomes()]


def block(c,pos,group):
    for child in group:
        child.legal.clear()
    record=run_block(c,pos,group,[a.plastic for a in ARMS])
    for row,child in zip(record["rows"],group,strict=True):
        row["menus"]=list(child.legal)
        assert len(child.legal)==row["events"].get("legal",0)
    return record


def compact(body):
    rows=[]
    for row in body["rows"]:
        rows.append({k:v for k,v in row.items() if k!="checkpoint"} |
                    {"somatic":digest(row["checkpoint"]["phenotype"])})
    return {**body,"rows":rows}


def summary(c,blocks,contract,chain):
    base=summarize(blocks,c,len(ARMS))
    rows=[]
    for i,arm in enumerate(ARMS):
        visits=[b["rows"][i] for b in blocks]
        for d in (0,1):
            final=[x["score"] for x in visits[-1]["exams"][d] if x["cut"]==96]
            assert len(final)==3
            base[i][d].append(float(np.mean(final)))
        tally=Counter()
        for row in visits:
            tally.update(row["events"])
        divergence={k:[] for k in ("practica","examen","cuerpo")}
        for pos,(body,row) in enumerate(zip(blocks,visits,strict=True)):
            neutral=body["rows"][0]
            for k,field in (("practica","practice"),("examen","exams"),("cuerpo","somatic")):
                if row[field]!=neutral[field]:
                    divergence[k].append(pos)
        if i==SHAM:
            assert not any(divergence.values())
            assert all(b["rows"][0]["menus"]==v["menus"] for b,v in zip(blocks,visits,strict=True))
        menus=[ev for row in visits for ev in row["menus"]]
        margin=20**arm.dose if arm.gene=="margen" else 1.
        assert all((ev[2]=="reactivar")==(ev[3]>margin) for ev in menus)
        rows.append(dict(arm=arm.name,metrics=base[i],events=dict(tally),divergence=divergence,
                         with_archive=sum(row["cold"]>0 for row in visits)))
    legal=[ev for b in blocks for ev in b["rows"][0]["menus"]]
    neutral=dict(legal=len(legal),menus_changed={str(x):sum((ev[3]>1.)!=(ev[3]>20.**x) for ev in legal)
                for x in DOSES},wakes=sum(ev[2]=="reactivar" for ev in legal))
    return dict(cell=asdict(c),contract=contract,chain=chain,fields=METRICS,rows=rows,neutral=neutral)


def contract(c,registry):
    return digest(dict(registry=registry,cell=asdict(c),birth=c.birth(),
                       slots=[(a.name,a.plastic,g.to_dict()) for a,g in zip(ARMS,genomes(),strict=True)]))


def check_receipt(home,pos,stamp,previous):
    data=home/f"b{pos}.json.gz"
    rec=load_json(home/f"b{pos}.recibo.json")
    if (rec["contract"],rec["previous"],rec["sha"])!=(stamp,previous,sha(data)):
        raise ValueError(f"recibo incompatible en {data}")
    return rec["sha"]


def execute(job):
    c,registry=job
    stamp=contract(c,registry)
    home=c.home()
    path=home/"resumen.json"
    previous=None
    with worker_lock(home/"grupo.lock"):
        if path.exists():
            for pos in range(5):
                previous=check_receipt(home,pos,stamp,previous)
            existing=load_json(path)
            if existing["contract"]!=stamp or existing["chain"]!=previous:
                raise ValueError("resumen incompatible con las partidas")
            return path
        children=newborns(c)
        blocks=[]
        for pos in range(5):
            raw,mark=home/f"b{pos}.json.gz",home/f"b{pos}.recibo.json"
            if mark.exists():
                previous=check_receipt(home,pos,stamp,previous)
                body=read_group(raw)
                children=[ObservedChild.rehydrate(row["checkpoint"]) for row in body["rows"]]
            else:
                start,cpu=time.perf_counter(),time.process_time()
                body=block(c,pos,children)
                write_group(raw,body)
                rec=dict(contract=stamp,previous=previous,sha=sha(raw),wall=time.perf_counter()-start,
                         cpu=time.process_time()-cpu,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                save_json(mark,rec,exclusive=True)
                previous=rec["sha"]
            if (body["position"],body["stream"],body["task"])!=(pos,c.streams()[pos],c.tasks()[pos]):
                raise ValueError("bloque fuera de orden")
            if blocks and any(cur["start"]!=old["end"] for cur,old in zip(body["rows"],blocks[-1]["rows"],strict=True)):
                raise ValueError("estado discontinuo")
            blocks.append(compact(body))
        commit(path,summary(c,blocks,stamp,previous))
    return path


def simulate(panel,registry,workers):
    cells=trials(panel)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers,len(cells))) as pool:
        futures=[pool.submit(execute,(c,registry)) for c in cells]
        paths=[]
        for i,future in enumerate(as_completed(futures),1):
            paths.append(future.result())
            if i%72==0 or i==len(cells):
                print(f"{panel} · {i}/{len(cells)} lotes",flush=True)
    commit(OUT/(panel+"_sellado.json"),dict(registry=registry,files={str(p.relative_to(OUT)):sha(p) for p in sorted(paths)}))
    clock=OUT/(panel+"_tiempo.json")
    if not clock.exists():
        commit(clock,dict(workers=workers,wall_s=time.perf_counter()-start))
