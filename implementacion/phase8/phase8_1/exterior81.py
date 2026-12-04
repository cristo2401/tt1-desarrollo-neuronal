"""Nacimientos exteriores después del cierre del pedigrí. Ninguna medida vuelve a la selección."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import time

from base72 import load_json, sha
from birth80 import MARGIN
from diseno81 import ARMS, BANKS, GENERATIONS, OUT, RUNS, SIZE, commit, founder, world
from evolucion81 import generation_file
from neurodev_phase4.genome.representation import TypedGenome
from vida81 import lives

GROUP = 10


def tag(genome, active):
    return genome.genome_hash + ("/plastico" if active else "/congelado")


def catalogue(run):
    origin = founder(run)
    ordered = {}
    refs = {}
    def add(genome,active):
        ident = tag(genome,active)
        ordered.setdefault(ident,dict(genome=genome.to_dict(), active=active, id=ident))
        return ident
    add(origin,True)
    add(origin,False)
    for arm in ARMS:
        for g in range(GENERATIONS):
            rec = load_json(generation_file(run,arm,g))
            leader = rec["parents"][0]
            ids = list(range(SIZE)) if g in (0,3) else sorted({leader,*rec["sample"]})
            individuals = {}
            for j in ids:
                genome = TypedGenome.from_dict(rec["genomes"][j])
                individuals[str(j)] = [add(genome,True),add(genome,False)]
            row = dict(leader=leader,sample=rec["sample"],slots=individuals)
            if arm=="curva" and g==3:
                chosen = TypedGenome.from_dict(rec["genomes"][leader])
                vec = list(chosen.values)
                vec[MARGIN] = 0.
                ablated = replace(chosen, genome_id=chosen.genome_id+"/ablacion", values=tuple(vec),
                                  parent_ids=(chosen.genome_id,), generation=chosen.generation+1, birth_operation="ABLACION_MARGEN")
                row["ablated"] = add(ablated,True)
            refs[f"{arm}/{g}"] = row
    return dict(run=run, refs=refs, subjects=list(ordered.values()), founder=tag(origin,True))


def verify_frozen():
    path=OUT/"linajes_sellados.json"
    frozen=load_json(path)
    for name,h in frozen["files"].items():
        if sha(OUT/name)!=h:
            raise ValueError(f"cambió una genealogía de selección en {name}")
    return sha(path)


def exam_job(job):
    run, bank, mirror, batch, entries, mode, stamp = job
    home=OUT/"exterior"/f"r{run}"/bank/f"orden{mirror}"/f"lote{batch:02}"
    genomes=[TypedGenome.from_dict(p["genome"]) for p in entries]
    active=[p["active"] for p in entries]
    summary=lives(world("exterior",run,0,bank,mirror),mode if bank=="flechas" else "original",
                  genomes,active,home,stamp)
    summary.update(ids=[p["id"] for p in entries])
    path=home/"medidas.json"
    commit(path,summary)
    return path


def evaluate_all(workers):
    source=verify_frozen()
    design=load_json(OUT/"registro_evolucion.json")
    catalogues=[catalogue(r) for r in RUNS]
    record=dict(lineages=source, registry=sha(OUT/"registro_evolucion.json"), catalogues=catalogues, chunk=GROUP)
    stamp=commit(OUT/"registro_exterior.json",record)
    jobs=[]
    for record in catalogues:
        entries=record["subjects"]
        for bank in BANKS:
            for mirror in range(2):
                for start in range(0,len(entries),GROUP):
                    jobs.append((record["run"],bank,mirror,start//GROUP,entries[start:start+GROUP],design["mode"],stamp))
    paths=[]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
        futures=[pool.submit(exam_job,job) for job in jobs]
        for i,f in enumerate(as_completed(futures),1):
            paths.append(f.result())
            if i%32==0 or i==len(futures):
                print(f"Evaluación exterior · {i}/{len(futures)} lotes",flush=True)
    commit(OUT/"exterior_sellado.json",dict(catalogue=stamp,files={str(p.relative_to(OUT)):sha(p) for p in sorted(paths)}))
    if not (OUT/"coste_exterior.json").exists():
        commit(OUT/"coste_exterior.json",dict(workers=workers,wall_s=time.perf_counter()-start))
