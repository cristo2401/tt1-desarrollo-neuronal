from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import time
from base72 import load_json,sha,worker_lock
from diseno_progreso import METHODS,N,OUT,register,registry
from diseno81 import commit
from vidas_progreso import lot
from analisis_progreso import analyse


def train(stamp,workers):
    jobs=[(p,m,stamp) for p in range(N) for m in METHODS]
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(lot,j) for j in jobs]
        files=[]
        for f in as_completed(futures):
            files.append(f.result())
            if len(files)%12==0:
                print("Lotes",len(files),"/",len(jobs),flush=True)
    commit(OUT/"vidas_sello.json",dict(source=stamp,files={k:sha(OUT/k) for k in sorted(files)}))
    if not (OUT/"tiempo.json").exists():
        commit(OUT/"tiempo.json",dict(workers=workers,wall_s=time.monotonic()-t))


def check(stamp):
    seal=load_json(OUT/"vidas_sello.json")
    assert seal["source"]==stamp and len(seal["files"])==N*len(METHODS)
    assert all(sha(OUT/k)==v for k,v in seal["files"].items())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("registro","entrenar","analisis","auditar","informe","verificar","todo"))
    parser.add_argument("--workers",default=16,type=int)
    a=parser.parse_args()
    if a.workers<1:
        parser.error("se requiere al menos un trabajador")
    with worker_lock(OUT/"campana.lock"):
        stage=a.stage
        if stage in ("registro","todo"):
            from report_short import verify
            verify()
            register()
        stamp=registry()
        if stage in ("entrenar","todo"):
            train(stamp,a.workers)
        if stage in ("analisis","todo"):
            check(stamp)
            analyse(stamp)
        if stage in ("auditar","todo"):
            from auditar_progreso import audit
            check(stamp)
            audit(stamp,a.workers)
        if stage in ("informe","todo"):
            from informe_progreso import report
            report()
        if stage in ("verificar","todo"):
            from informe_progreso import verify
            verify()


if __name__=="__main__":
    main()
