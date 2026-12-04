"""Calibración sin linajes y registro de la tarea y de los dos mínimos de retención."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from base72 import load_json, sha
from diseno81 import BANKS, HERE, OUT, PREV, RUNS, alleles, commit, founder, world
from vida81 import lives


def registration():
    from report80 import verify_closure
    verify_closure()
    files = {p:sha(HERE/p) for p in ("PROTOCOLO.md","run.sh","diseno81.py","vida81.py","calibrar81.py")}
    return commit(OUT/"registro_calibracion.json", dict(files=files, stage80=sha(PREV/"artifacts/cierre.json"),
                                                       splits=["calibracion","seleccion","exterior"], units=list(RUNS)))


def calibrate_job(job):
    run, bank, variant, registered = job
    base = founder(run)
    genomes = [base, base]
    plastic = [True, False]
    if bank=="flechas" and variant=="parcial":
        genomes += [alleles(base, 0., m, f"cal-{run}-{m}", 1, "SONDA") for m in (-1.,1.)]
        plastic.extend((True, True))
    home = OUT/"calibracion"/str(run)/bank/variant
    return lives(world("calibracion",run,0,bank),variant,genomes,plastic,home,registered)


def calibrate(workers):
    stamp = registration()
    jobs = [(r,b,v,stamp) for r in RUNS for b in BANKS for v in (("original","parcial") if b=="flechas" else ("original",))]
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
        runs = list(pool.map(calibrate_job, jobs))
    rows = {f"{r}/{b}/{v}":result for (r,b,v,_),result in zip(jobs,runs,strict=True)}
    partial = [rows[f"{r}/flechas/parcial"]["entries"] for r in RUNS]
    legal = sum(int(v[0]["events"].get("legal",0)>0) for v in partial)
    crossing = [v[0]["events"].get("sensible_rango",0) for v in partial]
    benefit = float(np.mean([v[0]["auc"]-v[1]["auc"] for v in partial]))
    variant = "parcial" if legal >= 4 and sum(crossing)>=12 and np.count_nonzero(crossing)>=3 and benefit>=25 else "original"
    floors = {}
    for b in BANKS:
        mode = variant if b=="flechas" else "original"
        ret = [rows[f"{r}/{b}/{mode}"]["entries"][0]["retention"] for r in RUNS]
        floors[b] = float(max(0,5*np.floor((np.quantile(ret,.25)-5)/5)))
    record = dict(registry=stamp, mode=variant, floors=floors, legal_worlds=legal, sensitive=crossing, gain=benefit, rows=rows)
    commit(OUT/"calibracion.json",record)
    print(f"Calibración · flechas {variant} · sensibles por mundo {crossing} · retención {floors}",flush=True)
    return record
