"""Ejecución reanudable de un currículo con mapas emparejados por habilidad y visita."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import resource
import time

import numpy as np
from banks80 import grid_game, grid_inputs, view
from base72 import digest, load_json, save_json, sha, worker_lock
from birth80 import Child, nacer
from design_r2 import read_group, write_group
from development_r1 import physical
from diseno81 import BANKS, CUTS, RUNS, commit
from diseno_r1 import MAPS, OUT, canonical, chronological, group_home, stream_indices, subjects
from vida81 import arrow_cue, block_run, count_event, exam, summarize, train_arrows


def variant(bank):
    return "parcial" if bank == "flechas" else "original"


def group_contract(w, order, genes, active, stamp):
    return digest(dict(registry=stamp, world=w.__dict__, order=order,
                       genomes=[g.to_dict() for g in genes], plastic=active))


def addressed_block(w, position, stream, children, active):
    """La dirección de los estímulos pertenece a la visita. La edad pertenece al currículo."""
    task = w.order[stream]
    mode = variant(w.bank)
    starts = [digest(c.sealed()) for c in children]
    counts = [Counter() for _ in children]
    exams = [[] for _ in children]
    tapes = [sha256() for _ in children]
    peaks = [physical(c.member)["total"] for c in children]
    prepared = grid_inputs(w.panel,w.unit,stream,-1,task,True) if w.bank=="morpho" else None
    for e in range(97):
        if e in CUTS:
            targets = range(3) if e==96 and position==4 else (task,)
            for target in targets:
                for rows, item in zip(exams,exam(w,mode,stream,e,target,children),strict=True):
                    rows.append(item)
        if e==96:
            break
        cue = arrow_cue(w,mode,task,stream,"practica",e//8) if prepared is None else tuple(prepared[1][e])
        for c, plastic, tally in zip(children,active,counts,strict=True):
            if plastic:
                count_event(tally,c.begin_cue(cue),c.rules.margin)
        models = [view(c,cue) for c in children]
        traces = (train_arrows(w,stream,e,task,cue,models) if prepared is None
                  else grid_game(prepared[0][e],cue,task,models)[0])
        for i,(c,tr,plastic) in enumerate(zip(children,traces,active,strict=True)):
            if plastic:
                count_event(counts[i],c.finish(tr),c.rules.margin)
            tape = np.column_stack((tr["tag"],tr["action"],tr["reward"])).astype("<i2")
            tapes[i].update(tape.tobytes())
            peaks[i] = max(peaks[i],physical(c.member)["total"])
    rows = []
    for i,c in enumerate(children):
        snapshot = c.sealed()
        cold = len(c.member.body.heads[0].cold)
        if (c.pending is not None or c.member.age != (96*(position+1) if active[i] else 0)
                or peaks[i]>64 or cold>1):
            raise ValueError("estado o edad incoherentes con el bloque cronológico")
        rows.append(dict(start=starts[i],end=digest(snapshot),checkpoint=snapshot,exams=exams[i],
                         practice_sha=tapes[i].hexdigest(),events=dict(counts[i]),stored=peaks[i],cold=cold))
    return dict(block=position,task=task,rows=rows)


def run_block(w, order, position, children, active):
    stream = stream_indices(order)[position]
    if stream==position:
        record = block_run(w,variant(w.bank),stream,children,active)
    else:
        record = addressed_block(w,position,stream,children,active)
    record.update(block=position, stream_block=stream)
    return record


def group(w, order, genes, active, home, stamp):
    if not genes or len(genes) != len(active):
        raise ValueError("lote desalineado")
    contract = group_contract(w, order, genes, active, stamp)
    curriculum = chronological(w, order)
    cache = []
    children = [nacer(g, w.birth_seed) for g in genes]
    previous = None
    with worker_lock(home/"grupo.lock"):
        for position, stream in enumerate(stream_indices(order)):
            data_file = home/f"b{position}.json.gz"
            mark = home/f"b{position}.recibo.json"
            if mark.exists():
                rec = load_json(mark)
                if (rec["contract"], rec["parent"], rec["sha"]) != (contract, previous, sha(data_file)):
                    raise ValueError(f"cadena alterada en {data_file}")
                data = read_group(data_file)
                children = [Child.rehydrate(r["checkpoint"]) for r in data["rows"]]
            else:
                clock, cpu = time.perf_counter(), time.process_time()
                data = run_block(w, order, position, children, active)
                write_group(data_file, data)
                rec = dict(contract=contract, parent=previous, sha=sha(data_file), cpu=time.process_time()-cpu,
                           wall=time.perf_counter()-clock, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                save_json(mark, rec, exclusive=True)
            if (data["block"], data["stream_block"], data["task"]) != (position, stream, curriculum.order[position]):
                raise ValueError("cursor o dirección de mapa incompatible")
            if cache and any(r["start"] != p["end"] for r,p in zip(data["rows"],cache[-1]["rows"],strict=True)):
                raise ValueError("estado somático discontinuo")
            previous = rec["sha"]
            cache.append({**data, "rows":[{k:v for k,v in row.items() if k!="checkpoint"} for row in data["rows"]]})
    summary = dict(contract=contract, chain=previous, world=curriculum.__dict__, canonical_world=w.__dict__, order=order,
                   genome_ids=[g.genome_hash for g in genes], entries=[summarize(curriculum, cache, i) for i in range(len(genes))])
    commit(home/"medidas.json", summary)
    return summary


def jobs(stage):
    return [(stage,p,r,i,b,o) for r in RUNS for i in range(MAPS) for b in BANKS for p in range(2) for o in (0,1)]


def run_job(job):
    (stage,p,r,i,b,o), stamp = job
    home = group_home(stage,p,r,i,b,o)
    genes = subjects(r)
    stamp = effective_stamp(stage,o,stamp)
    group(canonical(stage,p,r,i,b),o,genes,[True]*len(genes),home,stamp)
    return home/"medidas.json"


def effective_stamp(stage, order, stamp):
    if stage=="desarrollo" and order==0:
        return sha(OUT/"registro.json")
    return stamp


def run_stage(stage, stamp, workers):
    work = jobs(stage)
    paths = []
    clock = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers,len(work))) as pool:
        futures = [pool.submit(run_job,(j,stamp)) for j in work]
        for n, future in enumerate(as_completed(futures),1):
            paths.append(future.result())
            if n%48==0 or n==len(futures):
                print(f"{stage} · {n}/{len(futures)} lotes",flush=True)
    seal = dict(registry=stamp, files={str(p.relative_to(OUT)):sha(p) for p in sorted(paths)})
    commit(OUT/(stage+"_sellado.json"),seal)
    timing = OUT/(stage+"_tiempo.json")
    if not timing.exists():
        commit(timing,dict(workers=workers, wall_s=time.perf_counter()-clock))
