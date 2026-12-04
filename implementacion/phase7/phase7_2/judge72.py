"""Frozen evaluations against common outsiders, protected families and paired cross-play."""
from itertools import combinations_with_replacement, product
from time import perf_counter
import numpy as np
from base72 import (OUT,ARMS,BLOCKS,CUTS,FAMILIES,KNOWN,unit,digest,save_json,load_json,seal,verify,worker_lock)
from arena72 import tickets, play
from league72 import checkpoint

NODES=("din_reciente@12","din_archivo@12","fija_reciente@12","fija_archivo@12",
       "din_reciente@4","din_archivo@8","recolector")
PROXY=("recolector","cauta_N","reactivo","alternante")


def reference_bank():
    out={}
    for i in (0,1):
        for t in (0,6,12):
            out[f"externa_{i}_{t:02d}"]=checkpoint("referencias",i,"din_reciente",t)["views"][i]
    return out


def formal_names(panel):
    if panel in ("piloto","precision"):
        return list(PROXY)
    if panel not in ("principal","replica"):
        raise ValueError(panel)
    offset=0 if panel=="principal" else 2
    return [f"{f}/{v}" for f in FAMILIES for v in (offset,offset+1)]


def evaluate(fixtures, batch, terrain, held_factory=None):
    """Each fixture appears on all identical ordered seats and maps, with independent actor streams per seat."""
    margins=[]
    chunk=max(1,384//len(batch))
    for k in range(0,len(fixtures),chunk):
        group=fixtures[k:k+chunk]
        lhs,rhs=zip(*group,strict=True)
        raw=play([x for x in lhs for _ in batch],[y for y in rhs for _ in batch],
                 batch*len(group),terrain=terrain,held_factory=held_factory)
        margins.extend(raw.reshape(len(group),len(batch)).astype(int).tolist())
    return margins


def descriptions(panel,i):
    refs=reference_bank()
    outsiders={**{k:k for k in KNOWN},**refs}
    new=formal_names(panel)
    models={(arm,t):checkpoint(panel,i,arm,t)["views"] for arm in ARMS for t in CUTS}
    def cells(terrain):
        jobs=[]
        def add(tag,left,right):
            jobs.append((tag,left,right))
        for arm in ARMS:
            for t in CUTS:
                if terrain!="normal" and t!=BLOCKS:
                    continue
                for m,body in enumerate(models[arm,t]):
                    common=outsiders if terrain=="normal" else {k:k for k in KNOWN}
                    for name,rival in common.items():
                        add(["comun",arm,t,m,name],body,rival)
                    if t==BLOCKS or (terrain=="normal" and panel in ("principal","replica")):
                        for name in new:
                            add(["familia",arm,t,m,name],body,name)
        for name in new:
            add(["control","recolector",BLOCKS,0,name],"recolector",name)
        if terrain=="normal":
            for left,right in combinations_with_replacement(NODES,2):
                def members(name):
                    if name=="recolector":
                        return ["recolector"]
                    arm,t=name.split("@")
                    return models[arm,int(t)]
                l,r=members(left),members(right)
                pairs=[(0,len(r)-1)] if left==right else list(product(range(len(l)),range(len(r))))
                for j,k in pairs:
                    add(["matriz",left,right,j,k],l[j],r[k])
        return jobs
    return cells


def examine(job):
    panel,i,pairs=job
    home=unit(panel,i)
    end=home/"juicio_sello.json"
    with worker_lock(home/"juicio.lock"):
        if end.exists():
            verify(end)
            if load_json(home/"juicio.json")["pairs"]!=pairs:
                raise ValueError("examen incompatible")
            return
        verify(home/"entrenamiento_sello.json")
        factory=None
        if panel not in ("piloto","precision"):
            verify(OUT/"entrenamientos_sello.json")
            from reservados72 import Reserved
            factory=Reserved
        start=perf_counter()
        cells=descriptions(panel,i)
        tables={}
        for terrain in ("normal","barreras"):
            items=cells(terrain)
            batch=tickets(panel,i,"examen_"+terrain,pairs)
            margins=evaluate([(l,r) for _,l,r in items],batch,terrain,factory)
            tables[terrain]=[dict(key=key,margins=raw) for (key,_,_),raw in zip(items,margins,strict=True)]
        path=home/"juicio.json"
        save_json(path,dict(panel=panel,league=i,pairs=pairs,tables=tables,seconds=perf_counter()-start))
        seal(end,[path,home/"entrenamiento_sello.json",OUT/"referencias_sello.json"])
