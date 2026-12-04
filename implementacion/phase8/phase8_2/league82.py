"""Genealogías recíprocas, archivo de rivales y liga donante sin realimentación local."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import permutations
import time

import numpy as np
from arena72 import freeze, play, ticket
from base72 import digest, load_json, sha
from birth80 import Child
from design_r2 import read_group
from design82 import (DONOR, METHODS, N, OUT, PROBES, ROUNDS, SIZE, SPECIAL, VERSION, World, breed, finished,
                      founding_bank, genesis, home, key, rank, source, TypedGenome)
from diseno81 import commit
from motor82 import Unit, points, run_lives
from retorno_r4 import NoWake


def workers_stage(fn,jobs,n,label):
    start=time.perf_counter()
    files=[]
    with ProcessPoolExecutor(max_workers=min(n,len(jobs))) as pool:
        pending=[pool.submit(fn,j) for j in jobs]
        for f in as_completed(pending):
            files.append(f.result())
            if len(files)%32==0 or len(files)==len(pending):
                print(f"{label} · {len(files)}/{len(pending)}",flush=True)
    clock=OUT/(label+"_tiempo.json")
    if not clock.exists():
        commit(clock,dict(workers=n,wall_s=time.perf_counter()-start))
    return sorted(files)


def seal(tag,dependency,files):
    return commit(OUT/(tag+"_sello.json"),dict(source=dependency,files={str(f.relative_to(OUT)):sha(f) for f in files}))


def verify_seal(tag,dependency):
    path=OUT/(tag+"_sello.json")
    mark=load_json(path)
    if mark["source"]!=dependency or any(sha(OUT/f)!=h for f,h in mark["files"].items()):
        raise ValueError(f"sello inválido en {tag}")
    return sha(path)


def profiles(pod, entries):
    records={}
    for panel, pairs in (("ajuste",16),("control",32)):
        raw=[]
        for rival in PROBES:
            batch=[ticket(VERSION+"/sondas/"+panel,pod,rival,p,s) for p in range(pairs) for s in (0,1)]
            rows=[]
            for j in range(0,len(entries),4):
                part=entries[j:j+4]
                margins=play([entry["model"] for entry in part for _ in batch],[rival]*(len(part)*len(batch)),batch*len(part))
                rows.extend(margins.reshape(len(part),len(batch)).astype(int).tolist())
            raw.append(rows)
        records[panel]=raw
        scores=points(raw).T
        for entry, score in zip(entries,scores,strict=True):
            entry[panel]=score.tolist()
    return records


def prepare(job):
    pod,stamp=job
    dst=OUT/"fundadores"/f"l{pod:02d}.json"
    if dst.exists():
        assert load_json(dst)["registro"]==stamp
        return dst
    entries=[dict(v) for side in (0,1) for v in founding_bank(pod,side)]
    raw=profiles(pod,entries)
    commit(dst,dict(registro=stamp,views=[entries[:2],entries[2:]],profiles=raw))
    return dst


@lru_cache(maxsize=32)
def founders(pod):
    return load_json(OUT/"fundadores"/f"l{pod:02d}.json")["views"]


@lru_cache(maxsize=64)
def history(pod,method,g):
    return finished(pod,method,g)


def chosen(pod,method,g,side):
    if g<0:
        return founders(pod)[side]
    info=history(pod,method,g)["sides"][side]
    return [info["views"][i] for i in info["parents"]]


def distance(a,b,field="ajuste"):
    return float(np.mean(np.abs(np.asarray(a[field])-b[field])))


def match_donor(target,pool):
    i,j=min(permutations(range(len(pool)),2),
            key=lambda k:(distance(target[0],pool[k[0]])+distance(target[1],pool[k[1]]),k))
    return [pool[i],pool[j]]


def adversaries(pod,method,g,side):
    other=1-side
    start=founders(pod)[other]
    audit={}
    if g==0 or method=="fijo":
        peers=start
    elif method=="donante":
        target=chosen(pod,"reciente",g-1,other)
        pool=history(pod,DONOR,g-1)["sides"][other]["views"]
        peers=match_donor(target,pool)
        audit=dict(target=[v["id"] for v in target],source=[v["id"] for v in pool],
                   fit=[distance(x,y) for x,y in zip(target,peers,strict=True)],
                   check_profile=[distance(x,y,"control") for x,y in zip(target,peers,strict=True)],
                   check_strength=[abs(float(np.mean(x["control"])-np.mean(y["control"]))) for x,y in zip(target,peers,strict=True)])
    elif method in ("liga","diversa"):
        current=chosen(pod,method,g-1,other)[0]
        archive=start+[v for old in range(g-1) for v in chosen(pod,method,old,other)]
        p=(key("archivo",pod,g,other)%len(archive) if method=="liga" else
           max(range(len(archive)),key=lambda j:distance(current,archive[j])))
        peers=[current,archive[p]]
        audit=dict(available=[v["id"] for v in archive],archive_index=p,
                   diversity=distance(current,peers[1]),distances=[distance(current,v) for v in archive])
    else:
        peers=chosen(pod,method,g-1,other)
    return [*peers,source(SPECIAL,SPECIAL,-1,-1,-1,-1)],audit


def cohort(pod,method,g,side):
    if g==0:
        return genesis(pod,side,method)
    return [TypedGenome.from_dict(v) for v in history(pod,method,g-1)["sides"][side]["offspring"]]


def model_mode(method):
    return "apagado" if method=="sin_reactivar" else "plastico"


def train(job):
    pod,method,g,stamp=job
    folder=home(pod,method,g)
    genes=[cohort(pod,method,g,s) for s in (0,1)]
    conditions=[adversaries(pod,method,g,s) for s in (0,1)]
    name="donante_independiente" if method==DONOR else "seleccion"
    units=[Unit(World(name,pod,g,s,r),genes[s],[model_mode(method)]*SIZE,conditions[s][0])
           for s in (0,1) for r in range(4)]
    plan=dict(stamp=stamp, participants=[[v.to_dict() for v in side] for side in genes],
              rivals=[[{k:v for k,v in op.items() if k!="model"} for op in cond[0]] for cond in conditions],
              schedules=[x[1] for x in conditions])
    design=commit(folder/"plan.json",plan)
    summaries=run_lives(folder,units,design)
    out=folder/"seleccion.json"
    if out.exists():
        record=load_json(out)
        assert record["lives"]==sha(folder/"resumen.json") and record["design"]==design
        return out
    final=read_group(folder/"b4.json.gz")
    scores=np.asarray([r["metrics"] for r in summaries["rows"]]).reshape(2,4,SIZE,-1).mean(axis=1)
    sides,all_views=[],[]
    for s in (0,1):
        cls=NoWake if method=="sin_reactivar" else Child
        adults=[cls.rehydrate(row["checkpoint"]) for row in final["rows"][s*4*SIZE:s*4*SIZE+SIZE]]
        ranking=rank(pod,s,method,g,genes[s],scores[s])
        selected=ranking[:2]
        genomes,links=breed(pod,s,method,g,[(i,adults[i]) for i in selected])
        entries=[source(freeze(ch.member),f"{pod}/{method}/g{g}/s{s}/i{i}",pod,s,g,i) for i,ch in enumerate(adults)]
        all_views.extend(entries)
        sides.append(dict(parents=selected,ranking=ranking,scores=scores[s].tolist(),views=entries,offspring=genomes,links=links))
    raw=profiles(pod,all_views)
    commit(out,dict(pod=pod,method=method,generation=g,design=design,lives=sha(folder/"resumen.json"),sides=sides,profiles=raw))
    return out


def train_all(stamp,workers):
    files=workers_stage(prepare,[(r,stamp) for r in range(N)],workers,"fundadores")
    previous=seal("fundadores",stamp,files)
    for g in range(ROUNDS):
        label=f"g{g}"
        jobs=[(r,m,g,previous) for r in range(N) for m in (*METHODS,DONOR)]
        files=workers_stage(train,jobs,workers,label)
        previous=seal(label,previous,files)
    return previous


def frozen(stamp):
    previous=verify_seal("fundadores",stamp)
    for g in range(ROUNDS):
        previous=verify_seal(f"g{g}",previous)
    return previous
