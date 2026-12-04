"""Factorial de mapas, acciones y nacimiento con dos lecturas congeladas del fenotipo."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import resource
import time

import numpy as np
from arena72 import field
from banks80 import NAMES, array_hash, grid_exam, grid_game, survey_on, view
from base72 import digest, load_json, save_json, sha, worker_lock
from birth80 import Child, nacer
from design_r2 import read_group, write_group
from development_r1 import physical
from diseno81 import CUTS, RUNS, SIZE, commit, founder
from diseno_arena import Cell, OUT, PANEL_REPS, genes, practice_tickets
from medidas_arena import FEATURES, features
from vida81 import count_event


def roster(c):
    candidates = genes(c.run)
    lives = [(g,c.birth(b),True) for b in (0,1) for g in candidates]
    if c.controls():
        lives.extend((founder(c.run),c.birth(0),active) for active in (True,False))
    return lives


def all_cells(panel):
    return [Cell(panel,r,rep,m,a,o) for r,rep,m,a,o in
            product(RUNS,range(PANEL_REPS[panel]),range(2),range(2),range(2))]


def contract(c,roster,registry):
    return digest(dict(cell=asdict(c),registry=registry,
                       slots=[(g.to_dict(),b,active) for g,b,active in roster]))


@lru_cache(maxsize=96)
def stimuli(map_name,action_name,stream,task):
    judged = practice_tickets(map_name,action_name,stream,task,"juego")
    scouts = practice_tickets(map_name,action_name,stream,task,"observacion")
    if {e.world for e in judged}&{e.world for e in scouts}:
        raise ValueError("mapa auxiliar compartido con práctica")
    cues,_ = survey_on(field(scouts,"normal"),scouts,[NAMES[task]]*len(scouts))
    stamp = digest(dict(game=[(t.world,t.seat,t.actor,t.rival) for t in judged],
                        scout=[(t.world,t.seat,t.actor,t.rival) for t in scouts],cues=array_hash(cues)))
    return judged,cues,stamp


def run_block(c,pos,children,active):
    stream,task = c.streams()[pos],c.tasks()[pos]
    tickets,cues,inputs = stimuli(c.space("mapa",c.layout),c.space("accion",c.action),stream,task)
    starts = [digest(ch.sealed()) for ch in children]
    events = [Counter() for _ in children]
    peaks = [physical(ch.member)["total"] for ch in children]
    tapes = [sha256() for _ in children]
    exams = [[[],[]] for _ in children]
    for e in range(97):
        if e in CUTS:
            targets = range(3) if pos==4 and e==96 else (task,)
            for t in targets:
                for deck in (0,1):
                    records = grid_exam(c.space("examen",deck),0,stream,e,t,children)
                    for saved,rec in zip(exams,records,strict=True):
                        saved[deck].append(dict(cut=e,task=t,**rec))
        if e==96:
            break
        cue = tuple(cues[e])
        for j,(ch,is_live) in enumerate(zip(children,active,strict=True)):
            if is_live:
                count_event(events[j],ch.begin_cue(cue),ch.rules.margin)
        traces = grid_game(tickets[e],cue,task,[view(ch,cue) for ch in children])[0]
        for j,(ch,tr,is_live) in enumerate(zip(children,traces,active,strict=True)):
            if is_live:
                count_event(events[j],ch.finish(tr),ch.rules.margin)
            tape = np.column_stack((tr["tag"],tr["action"],tr["reward"])).astype("<i2")
            tapes[j].update(tape.tobytes())
            peaks[j] = max(peaks[j],physical(ch.member)["total"])
    rows = []
    for j,ch in enumerate(children):
        snap = ch.sealed()
        cold = len(ch.member.body.heads[0].cold)
        if ch.member.age!=(96*(pos+1) if active[j] else 0) or ch.pending is not None or peaks[j]>64 or cold>1:
            raise ValueError("invariante física incumplida")
        rows.append(dict(start=starts[j],end=digest(snap),checkpoint=snap,practice=tapes[j].hexdigest(),
                         exams=exams[j],events=dict(events[j]),peak=peaks[j],cold=cold))
    return dict(position=pos,stream=stream,task=task,inputs=inputs,rows=rows)


def summarize(blocks,c,count):
    stats = []
    for j in range(count):
        pair = []
        for d in (0,1):
            curves = [[x["score"] for x in b["rows"][j]["exams"][d] if x["task"]==b["task"]] for b in blocks]
            final = {x["task"]:x["score"] for x in blocks[-1]["rows"][j]["exams"][d] if x["cut"]==96}
            ret = np.mean([final[t] for t in range(3) if t!=c.tasks()[-1]])
            pair.append(features(curves,c.tasks(),ret).tolist())
        stats.append(pair)
    return stats


def group(job):
    c,registry = job
    slots = roster(c)
    active = [a for _,_,a in slots]
    home = c.home()
    stamp = contract(c,slots,registry)
    prev = None
    children = [nacer(g,b) for g,b,_ in slots]
    blocks = []
    with worker_lock(home/"escritura.lock"):
        for pos in range(5):
            raw,mark = home/f"b{pos}.json.gz",home/f"b{pos}.recibo.json"
            if mark.exists():
                rec = load_json(mark)
                if (rec["contract"],rec["previous"],rec["sha"])!=(stamp,prev,sha(raw)):
                    raise ValueError(f"cadena alterada en {raw}")
                body = read_group(raw)
                children = [Child.rehydrate(row["checkpoint"]) for row in body["rows"]]
            else:
                started,cpu = time.perf_counter(),time.process_time()
                body = run_block(c,pos,children,active)
                write_group(raw,body)
                rec = dict(contract=stamp,previous=prev,sha=sha(raw),wall=time.perf_counter()-started,
                           cpu=time.process_time()-cpu,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                save_json(mark,rec,exclusive=True)
            prev = rec["sha"]
            if (body["position"],body["stream"],body["task"])!=(pos,c.streams()[pos],c.tasks()[pos]):
                raise ValueError("currículo discontinuo")
            if pos and any(a["end"]!=b["start"] for a,b in zip(blocks[-1]["rows"],body["rows"],strict=True)):
                raise ValueError("fenotipo discontinuo")
            blocks.append({**body,"rows":[{k:v for k,v in row.items() if k!="checkpoint"} for row in body["rows"]]})
        path = home/"resumen.json"
        commit(path,dict(contract=stamp,chain=prev,cell=asdict(c),features=FEATURES,
                         slots=[[g.genome_hash,b,a] for g,b,a in slots],metrics=summarize(blocks,c,len(slots))))
    return path


def simulate(panel,stamp,workers):
    cells = all_cells(panel)
    start = time.perf_counter()
    paths = []
    with ProcessPoolExecutor(max_workers=min(len(cells),workers)) as pool:
        work = [pool.submit(group,(c,stamp)) for c in cells]
        for i,f in enumerate(as_completed(work),1):
            paths.append(f.result())
            if i%48==0 or i==len(cells):
                print(f"{panel} · {i}/{len(cells)} lotes",flush=True)
    commit(OUT/(panel+"_sellado.json"),dict(registry=stamp,files={str(p.relative_to(OUT)):sha(p) for p in sorted(paths)}))
    timing = OUT/(panel+"_tiempo.json")
    if not timing.exists():
        commit(timing,dict(workers=workers,wall_s=time.perf_counter()-start))
