"""Selección con progenitores congelados por generación y pedigrí trazable de Phase 4."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

import numpy as np

from base72 import digest, load_json, sha
from birth80 import MARGIN, RATE
from diseno81 import (ARMS, BANKS, GENERATIONS, HERE, OUT, PREV, RUNS, SIZE,
                      alleles, commit, founder, key, rng, world)
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase4.lineage.genealogy import Genealogy
from vida81 import lives


def sample_slots(run, generation):
    return list(map(int,rng("muestra",run,generation).choice(SIZE,2,replace=False)))


def reflect(x):
    return 1. - abs((x+1.) % 4. - 2.)


def populate(run, arm, generation, previous=None):
    origin = founder(run)
    shuffled = list(map(int,rng("orden",run,generation).permutation(SIZE)))
    if generation == 0:
        offsets = rng("fundadores",run).uniform(size=SIZE-1)
        rates = np.r_[0., -.5+(np.arange(SIZE-1)+offsets)/(SIZE-1)]
    else:
        parents = [TypedGenome.from_dict(previous["genomes"][j]) for j in previous["parents"]]
    cohort, mutations = [], []
    for slot,j in enumerate(shuffled):
        ident = f"r{run}/{arm}/g{generation}/{slot}"
        meta = dict(draw_slot=j)
        if generation == 0:
            parent = origin
            rate, margin, op = rates[j], 0., "VARIACION_INICIAL" if j else "COPIA_FUNDADOR"
        elif j < 2:
            parent = parents[j]
            rate, margin, op = parent.values[RATE], parent.values[MARGIN], "COPIA"
        elif arm == "aleatoria":
            parent = origin
            rate, margin = rng("busqueda",run,generation,j).uniform(-1,1,size=2)
            op = "PROPUESTA_INDEPENDIENTE"
        else:
            parent = parents[(j-2)%2]
            z1, z2 = rng("mutacion",run,generation,j).normal(size=2)
            dr, dm = .4*z1, .6*z2 if arm != "solo_tasa" else 0.
            rate, margin = reflect(parent.values[RATE]+dr), reflect(parent.values[MARGIN]+dm)
            meta.update(noise=[float(dr),float(dm)])
            op = "MUTACION"
        child = alleles(parent,rate,margin,ident,generation,op)
        cohort.append(child)
        mutations.append(dict(**meta, parent=parent.genome_id, operation=op, raw=[rate,margin],
                              delta=[rate-parent.values[RATE],margin-parent.values[MARGIN]]))
    return cohort, mutations


def rank_population(run, generation, arm, banks, floors):
    draws = list(map(int,rng("desempate",run,generation).permutation(SIZE)))
    metrics = []
    for j in range(SIZE):
        rows = [banks[b]["entries"][j] for b in BANKS]
        deficits = [max(0.,floors[b]-r["retention"]) for b,r in zip(BANKS,rows,strict=True)]
        metrics.append(dict(auc=float(np.mean([r["auc"] for r in rows])),
                            terminal=float(np.mean([r["terminal"] for r in rows])),
                            deficit=sum(deficits), eligible=not any(deficits), tiebreak=draws.index(j)))
    if arm=="deriva":
        order = draws
    else:
        target = "terminal" if arm=="terminal" else "auc"
        order = sorted(range(SIZE),key=lambda i:(metrics[i]["deficit"],-metrics[i][target],metrics[i]["tiebreak"]))
    return metrics, order


def generation_file(run, arm, g):
    return OUT/"evolucion"/f"r{run}"/arm/f"g{g}.json"


def registration(cal):
    base = load_json(OUT/"registro_calibracion.json")
    for f,h in base["files"].items():
        if sha(HERE/f)!=h:
            raise ValueError(f"cambió el diseño calibrado en {f}")
    if sha(PREV/"artifacts/cierre.json")!=base["stage80"]:
        raise ValueError("cambió el antecedente registrado")
    code = ("campaña81.py","evolucion81.py","exterior81.py","diseno81.py","vida81.py","PROTOCOLO.md")
    record = dict(calibration=sha(OUT/"calibracion.json"), source={p:sha(HERE/p) for p in code}, arms=list(ARMS),
                  runs=list(RUNS), size=SIZE, generations=GENERATIONS, floors=cal["floors"], mode=cal["mode"],
                  endpoints="cambio poblacional G3-G0; curva frente a victoria final",
                  outer_sample={f"{r}/{g}":sample_slots(r,g) for r in RUNS for g in range(GENERATIONS)})
    return commit(OUT/"registro_evolucion.json",record)


def evolve_lineage(job):
    run, arm, stamp, floors, mode = job
    genealogy = Genealogy()
    genealogy.register(founder(run),arm)
    prev, parent_sha = None, None
    for g in range(GENERATIONS):
        genome, mutations = populate(run,arm,g,prev)
        for v in genome:
            genealogy.register(v,arm)
        path = generation_file(run,arm,g)
        banks = {}
        for b in BANKS:
            home = path.parent/f"g{g}"/b
            banks[b] = lives(world("seleccion",run,g,b),mode if b=="flechas" else "original",
                             genome,[True]*SIZE,home,stamp)
        metrics, ranking = rank_population(run,g,arm,banks,floors)
        record = dict(run=run, method=arm, generation=g, registry=stamp, parent_sha=parent_sha,
                      genomes=[v.to_dict() for v in genome], mutations=mutations, banks=banks,
                      metrics=metrics, ranking=ranking, parents=ranking[:2], sample=sample_slots(run,g),
                      reason=("sorteo" if arm=="deriva" else "terminal" if arm=="terminal" else "curva"))
        parent_sha = commit(path,record)
        prev = record
    lineage = dict(registry=stamp,last=parent_sha,pedigree=genealogy.state_dict())
    commit(path.parent/"genealogia.json",lineage)
    return run,arm


def evolve(workers):
    cal = load_json(OUT/"calibracion.json")
    stamp = registration(cal)
    jobs = [(r,a,stamp,cal["floors"],cal["mode"]) for r in RUNS for a in ARMS]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
        pending = [pool.submit(evolve_lineage,job) for job in jobs]
        for i, future in enumerate(as_completed(pending),1):
            run, arm = future.result()
            print(f"Genealogía cerrada {i}/{len(jobs)} · r{run} · {arm}",flush=True)
    files = sorted((OUT/"evolucion").glob("r*/*/g*.json"))
    assert len(files)==len(jobs)*(GENERATIONS+1)
    freeze = dict(registry=stamp,files={str(p.relative_to(OUT)):sha(p) for p in files})
    commit(OUT/"linajes_sellados.json",freeze)
    if not (OUT/"coste_seleccion.json").exists():
        commit(OUT/"coste_seleccion.json",dict(wall_s=time.perf_counter()-start,workers=workers))
