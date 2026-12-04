"""Register once, fit only on development, freeze, then run both scientific panels."""
import argparse
from time import perf_counter
from design_r1 import (ROOT,OUT,GAMES,PANELS,GROUP,CUTS,PAIRS,WARM,RAMP,seed,path,digest,sha,parallel,seal,verify,
                    save_json,load_json,worker_lock)
from calibrate_r1 import calibration
from trials_r1 import study

def jobs(kind,panels):
    return [(kind,g,p,i) for p in panels for g in GAMES for i in range(0,PANELS[p],GROUP)]

def job_paths(tasks):
    return [path(*job) for job in tasks]

def upstream():
    from pathlib import Path
    import arena70,arena72,learner71,world71,organism,anatomy53,risk53,policy_r13,life53,storage70,policies70
    inputs=[Path(m.__file__).resolve() for m in (arena70,arena72,learner71,world71,organism,anatomy53,
                                                  risk53,policy_r13,life53,storage70,policies70)]
    inputs.extend([risk53.OUT/"risk.joblib",risk53.OUT/"calibration.json",ROOT.parent/"phase7_2"/"artifacts"/"cierre.json"])
    # GALAXY.5.3 and R13 have independent sealed controller artifacts.
    inputs.extend([policy_r13.ART/"models"/"heads.joblib",policy_r13.ART/"selection.json",policy_r13.ART/"fit_seal.json"])
    return inputs

def run_stage(tasks,workers):
    from risk53 import policy
    policy()
    start=perf_counter()
    parallel(study,tasks,workers)
    print(f"{tasks[0][:1]} · {len(tasks)} grupos verificados · {perf_counter()-start:.1f} s",flush=True)

def register():
    reg=OUT/"registro.json"
    locked=OUT/"protocolo_sello.json"
    if locked.exists():
        verify(locked)
        return
    cal=calibration()
    save_json(OUT/"calibracion.json",cal)
    save_json(reg,dict(namespace="TT1/7.2-R1",leagues=PANELS,group=GROUP,cuts=CUTS,exam_pairs=PAIRS,
                       education=WARM,ramp=RAMP,independent_geneses=True,split_order=list(PANELS)))
    seal(locked,[reg,OUT/"calibracion.json",ROOT/"PROTOCOL.md",ROOT/"REPARACION.md",
                 ROOT/"historico_checkpoint_v1"/"artifacts"/"evaluacion_sello.json",
                 ROOT/"historico_checkpoint_v1"/"artifacts"/"diagnostico_sello.json",*(ROOT/n for n in (
        "run.sh","design_r1.py","games_r1.py","development_r1.py","trials_r1.py","trigger_r1.py","calibrate_r1.py","campaign_r1.py","test_r1.py")), *upstream()])

def freeze_trigger(workers):
    register()
    end=OUT/"controlador_sello.json"
    if end.exists():
        verify(end)
        return
    dev=jobs("gemelos",("desarrollo","seleccion"))
    run_stage(dev,workers)
    from trigger_r1 import fit
    if not (OUT/"controlador.json").exists():
        fit()
    seal(end,[OUT/"protocolo_sello.json",OUT/"controlador.json",*job_paths(dev)])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("smoke","registro","ajuste","experimento","informe","verificar","todo"))
    p.add_argument("--workers",type=int,default=16,choices=range(1,33))
    opts=p.parse_args()
    with worker_lock(OUT/"campana.lock"):
        if opts.stage=="smoke":
            for g in GAMES:
                study(("gemelos",g,"piloto",0))
            print(calibration(),flush=True)
            return
        if opts.stage=="verificar":
            from report_r1 import audit
            audit()
            return
        register()
        if opts.stage=="registro":
            return
        freeze_trigger(opts.workers)
        if opts.stage=="ajuste":
            return
        tests=[*jobs("gemelos",("principal","replica")),*jobs("ligas",("principal","replica"))]
        end=OUT/"evaluacion_sello.json"
        if end.exists():
            verify(end)
        else:
            run_stage(tests,opts.workers)
            seal(end,[OUT/"controlador_sello.json",*job_paths(tests)])
        if opts.stage!="experimento":
            from report_r1 import report,audit
            report()
            audit()

if __name__=="__main__":
    main()
