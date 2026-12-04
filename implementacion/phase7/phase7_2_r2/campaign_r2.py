"""Registration, labelled twins, live selection, sealed confirmation and full audit."""
import argparse
from time import perf_counter
from design_r2 import (ROOT,OUT,R1,KNOWN,WORLDS,SIZES,SETUPS,CUTS,PAIRS,jobs,group_file,load_json,save_json,
                       seal,verify,worker_lock,parallel,sha)
from trials_r2 import run_group
from selector_r2 import shortlist,freeze_selection

def register():
    target=OUT/"registro_sello.json"
    if target.exists():
        verify(target)
        return
    for phase in ("cierre","protocolo_sello"):
        spec=load_json(R1/"artifacts"/(phase+".json"))
        for filename,value in spec["files"].items():
            if sha(R1/filename)!=value:
                raise ValueError(f"la base científica R1 cambió en {filename}")
    meta=OUT/"registro.json"
    save_json(meta,dict(namespace="TT1/7.2-R2",sizes=SIZES,setups=SETUPS,cuts=CUTS,exam_pairs=PAIRS,
                       fit_worlds=KNOWN,held_worlds=WORLDS,engine="CPU vectorizada, Mamba ml-repro-pytorch"))
    inputs=[ROOT/n for n in ("run.sh","PROTOCOL.md","design_r2.py","worlds_r2.py","player_r2.py","trials_r2.py",
                             "selector_r2.py","campaign_r2.py","test_r2.py")]
    inputs.extend([R1/f for f in ("development_r1.py","games_r1.py","trials_r1.py","trigger_r1.py",
                                   "artifacts/controlador.json","artifacts/cierre.json","artifacts/protocolo_sello.json")])
    seal(target,[meta,*inputs])

def execute_groups(tasks,workers):
    from risk53 import policy
    policy()
    t=perf_counter()
    parallel(run_group,tasks,workers)
    print(f"{tasks[0][0]} · {len(tasks)} grupos · {perf_counter()-t:.1f} s",flush=True)

def fit(workers):
    output=OUT/"aspirantes_sello.json"
    if output.exists():
        verify(output)
        return
    tasks=jobs("gemelos",("ajuste","seleccion"),KNOWN)
    execute_groups(tasks,workers)
    shortlist()
    seal(output,[OUT/"registro_sello.json",OUT/"aspirantes.json",OUT/"estimadores.joblib",*[group_file(*j) for j in tasks]])

def calibrate(workers):
    output=OUT/"congelado_sello.json"
    if output.exists():
        verify(output)
        return
    tasks=jobs("liga",("ensayo",),KNOWN)
    execute_groups(tasks,workers)
    freeze_selection()
    seal(output,[OUT/"aspirantes_sello.json",OUT/"congelado.json",OUT/"estimadores.joblib",*[group_file(*j) for j in tasks]])

def held(workers):
    output=OUT/"confirmacion_sello.json"
    if output.exists():
        verify(output)
        return
    tasks=[*jobs("liga",("principal","replica"),WORLDS),*jobs("gemelos",("principal","replica"),WORLDS)]
    execute_groups(tasks,workers)
    seal(output,[OUT/"congelado_sello.json",*[group_file(*j) for j in tasks]])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("etapa",choices=("piloto","registro","ajuste","congelar","confirmar","informe","verificar","todo"))
    p.add_argument("--workers",type=int,default=16,choices=range(1,33))
    a=p.parse_args()
    with worker_lock(OUT/"campana.lock"):
        if a.etapa=="piloto":
            execute_groups([("gemelos",w,"piloto",0) for w in KNOWN],a.workers)
            return
        if a.etapa=="verificar":
            from evidence_r2 import audit
            verify(OUT/"cierre.json")
            audit(a.workers)
            print("Cierre y reproducción verificados.",flush=True)
            return
        register()
        if a.etapa=="registro":
            return
        fit(a.workers)
        if a.etapa=="ajuste":
            return
        calibrate(a.workers)
        if a.etapa=="congelar":
            return
        held(a.workers)
        if a.etapa!="confirmar":
            from report_r2 import report
            report(a.workers)

if __name__=="__main__":
    main()
