"""Plan público, una apertura lógica, campañas reanudables y verificación."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import time
import numpy as np
from base72 import digest,load_json,sha,worker_lock
from diseno81 import commit
from analisis84 import analyse,criterion,estimate,metrics
from diseno84 import FILES,HERE,OLD82,OUT,PUBLIC_SEEDS,integrity,open_once,plan,registered
from vida84 import PublicArena,births,run_lot,segment


def pilot(p):
    row=load_json(OUT/"cohortes.json")["rows"][2*p]
    children,tags,flags=births(row)
    ix=[tags.index(a) for a in ("g0","reciente","fundador","congelado")]
    gs=[children[i] for i in ix]
    engine=PublicArena(PUBLIC_SEEDS,p,0)
    before=digest(gs[-1].sealed())
    parts=[segment(engine,gs,[flags[i] for i in ix],lo,lo+24) for lo in range(0,96,24)]
    v,y=metrics([s["margins"] for part in parts for s in part["reads"]])
    assert all(c.member.age==96 for c in gs[:3]) and digest(gs[-1].sealed())==before
    assert np.all(y[:,3]==y[0,3]) and np.all(y[0]==y[0,0])
    return dict(p=p,metrics=v.tolist(),curves=y.T.tolist(),source=digest([part["training"] for part in parts]))


def calibrate():
    path=OUT/"calibracion.json"
    if path.exists():
        return
    with ProcessPoolExecutor(max_workers=2) as pool:
        pilots=list(pool.map(pilot,[0,8]))
    eco=load_json(OLD82/"resultados.json")["eco"]
    z=np.array(eco["units"])[:,eco["methods"].index("reciente"),:,eco["fields"].index("tiempo")]
    assert criterion([0]*25)==(96,False) and criterion([60]*25)==(0,True)
    assert criterion([0]*23+[60,60])==(96,True)
    commit(path,dict(source=sha(OUT/"plan.json"),public_sensitivity=eco["controls"],pilot=pilots,
            league_saving=estimate(z[:,0]-z[:,1]),panel_league=[estimate(v) for v in np.array_split(z[:,0]-z[:,1],2)],
            threshold=60,horizon=96,maps=16,sides=2,margin=-5,min_saving=4))


def prereg():
    base=load_json(OUT/"plan.json")
    assert base["prototype"]==sha(HERE/"PROTOCOLO.md") and base["roster"]==sha(OUT/"cohortes.json")
    assert load_json(OUT/"calibracion.json")["source"]==sha(OUT/"plan.json")
    return commit(OUT/"registro.json",dict(files={f:sha(HERE/f) for f in FILES},
                  plan=sha(OUT/"plan.json"),calibration=sha(OUT/"calibracion.json")))


def current():
    from adaptador84 import integration_stamp
    return integration_stamp()


def train(stamp,workers):
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_lot,(p,s,stamp)) for p in range(16) for s in (0,1)]
        files=[]
        for f in as_completed(futures):
            files.append(f.result())
            if len(files)%8==0:
                print(f"Campaña M8 · {len(files)}/32 lotes",flush=True)
    commit(OUT/"vidas_sello.json",dict(source=stamp,files={n:sha(OUT/n) for n in sorted(files)}))
    if not (OUT/"tiempo.json").exists():
        commit(OUT/"tiempo.json",dict(workers=workers,wall=time.perf_counter()-started))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","calibrar","registro","abrir","integrar","entrenar","analisis","auditar","informe","verificar","todo"))
    parser.add_argument("--workers",type=int,default=16)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("se requiere al menos un proceso")
    stage=args.stage
    with worker_lock(OUT/"campana.lock"):
        if stage in ("plan","todo"):
            plan()
        if stage in ("calibrar","todo"):
            calibrate()
        if stage in ("registro","todo"):
            prereg()
        if stage in ("abrir","todo"):
            print("Apertura lógica M8",open_once(),flush=True)
        if stage in ("integrar","todo"):
            from adaptador84 import seal_adapter
            seal_adapter()
        if stage in ("entrenar","todo"):
            train(current(),args.workers)
        if stage in ("analisis","todo"):
            analyse(current())
        if stage in ("auditar","todo"):
            from auditor84 import audit
            audit(current(),args.workers)
        if stage in ("informe","todo"):
            from informe84 import report
            report()
        if stage in ("verificar","todo"):
            from informe84 import verify
            verify()


if __name__=="__main__":
    main()
