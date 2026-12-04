"""Campaña pública 8.3 en el entorno Mamba del proyecto."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import time
from base72 import load_json,sha,worker_lock
from canales83 import run_channels
from design83 import METHODS,N,OUT,register,registry
from diseno81 import commit
from genes83 import run_genes
from stats83 import analyse


def run(stage,fn,stamp,workers):
    jobs=[(p,m,stamp) for p in range(N) for m in METHODS]
    paths=[]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(fn,j) for j in jobs]
        for future in as_completed(pending):
            paths.append(future.result())
            if len(paths)%12==0:
                print(stage,len(paths),"/",len(jobs),flush=True)
    commit(OUT/(stage+"_sello.json"),dict(source=stamp,files={path:sha(OUT/path) for path in sorted(paths)}))
    timing=OUT/(stage+"_tiempo.json")
    if not timing.exists():
        commit(timing,dict(workers=workers,wall_s=time.monotonic()-start))


def seals(stamp):
    for label in ("genes","canales"):
        v=load_json(OUT/(label+"_sello.json"))
        assert v["source"]==stamp and len(v["files"])==N*len(METHODS)
        assert all(sha(OUT/k)==h for k,h in v["files"].items())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("registro","genes","canales","analisis","cierre","verificar","todo"))
    parser.add_argument("--workers",type=int,default=16)
    opts=parser.parse_args()
    if opts.workers<1:
        parser.error("se requiere al menos un trabajador")
    with worker_lock(OUT/"campana.lock"):
        stage=opts.stage
        if stage in ("registro","todo"):
            from report82 import verify
            verify()
            register()
        stamp=registry()
        if stage in ("genes","todo"):
            run("genes",run_genes,stamp,opts.workers)
        if stage in ("canales","todo"):
            run("canales",run_channels,stamp,opts.workers)
        if stage in ("analisis","todo"):
            seals(stamp)
            analyse(stamp)
        if stage in ("cierre","todo"):
            from audit83 import audit
            from report83 import report
            seals(stamp)
            audit(stamp,opts.workers)
            report()
        if stage in ("verificar","todo"):
            from report83 import verify
            verify()


if __name__=="__main__":
    main()
