from time import perf_counter
from pathlib import Path
import numpy as np
from base71 import ROOT, OUT, ARENA, GALAXY, PANELS, parallel, load_json, save_json, seal, verify, worker_lock
from bridge71 import bridge
from qualification71 import qualify
from lives71 import one_life
from stats71 import sizing
from world71 import seed, roster


def run_panel(panel,n,pairs,workers):
    end = OUT/(panel+"_sello.json")
    if end.exists():
        verify(end)
        return
    start = perf_counter()
    parallel(one_life, [(panel,i,pairs) for i in range(n)], workers)
    files = [OUT/"vidas"/panel/f"{i:03d}"/"sello.json" for i in range(n)]
    cost = OUT/(panel+"_tiempo.json")
    save_json(cost, dict(seconds=perf_counter()-start,n=n,pairs=pairs,workers=min(n,workers)))
    seal(end,[cost,*files])


def pilot(workers):
    bridge(workers)
    q = qualify(workers)
    if not all(q["gates"].values()):
        raise ValueError("el desarrollo no validó el puente y el cruce")
    from risk53 import policy
    policy()
    run_panel("piloto",8,32,workers)


def register(workers):
    end = OUT/"registro_sello.json"
    if end.exists():
        verify(end)
        return
    pilot(workers)
    from audits71 import technical
    technical()
    from ablate71 import developmental
    developmental()
    size = sizing()
    choice = size["chosen"]
    if any((OUT/"vidas"/panel).exists() for panel in PANELS):
        raise ValueError("los jueces ya se abrieron")
    manifest = {panel:[dict(life=i,birth=str(seed(panel,i,"birth")), rivals=roster(panel,i),
                              worlds={s:[str(seed(panel,i,"map",s,k)) for k in range(n)]
                              for s,n in (("educacion",2),("practica_A",4),("transferencia",16),("retorno",8),
                                          ("juez_estandar",choice["pairs"]),("juez_pilares",choice["pairs"]))})
                       for i in range(choice["n"])] for panel in PANELS}
    keys = [v for life in sum(manifest.values(),[]) for group in life["worlds"].values() for v in group]
    refmaps = {str(int(v,16)) for group in load_json(ARENA/"artifacts/particiones.json")["panels"].values() for v in group}
    if len(set(keys)) != len(keys) or set(keys) & refmaps:
        raise ValueError("solapamiento de semillas")
    save_json(OUT/"particiones.json",dict(lives=manifest, future_namespaces=["TT1/7.2","TT1/8"]))
    save_json(OUT/"registro.json",dict(size=size,panel_outputs_at_registration=0,threshold_points=3.,
              shared_margin=-3.,bootstrap_lives=10000,calibration=load_json(OUT/"calificacion.json")["chosen"],
              reserved_opponents=["alternante","seguidor"],closed_to_future_novelty=True))
    past = [ARENA/"artifacts/entrega_sello.json",ARENA/"arena70.py",ARENA/"policies70.py",
            GALAXY/"galaxy_5_2_r8/organism.py", GALAXY/"galaxy_5_3/anatomy53.py",GALAXY/"galaxy_5_3/life53.py",
            GALAXY/"galaxy_5_2_r13/policy_r13.py", GALAXY/"galaxy_5_2_r12/policy_r12.py",
            GALAXY/"galaxy_5_2_r12/artifacts/models/values.joblib", GALAXY/"galaxy_5_3/risk53.py",
            GALAXY/"galaxy_5_3/artifacts/risk/risk.joblib",GALAXY/"galaxy_5_3/artifacts/risk/calibration.json",
            GALAXY/"galaxy_5_2_r13/artifacts/selection_seal.json",GALAXY/"galaxy_5_2_r13/artifacts/models/heads.joblib"]
    sources = ["world71.py","base71.py","learner71.py","game71.py","lives71.py","qualification71.py","bridge71.py",
               "stats71.py","experiment71.py","audits71.py","ablate71.py","gpu71.py","PROTOCOL.md","test71.py","run.sh","campaign71.py"]
    seal(end,[*(ROOT/s for s in sources), *past, *(OUT/s for s in ("registro.json","particiones.json","piloto_sello.json",
                                  "puente.json","calificacion.json","tecnica.json","perfil.json","bloqueos.json"))])


def execute(stage, workers):
    with worker_lock(OUT/"campana.lock"):
        if stage=="verify":
            from report71 import audit_delivery
            audit_delivery()
            print("Registros, checkpoints, cálculos y entrega íntegros.",flush=True)
            return
        if stage=="pilot":
            pilot(workers)
            print(sizing()["chosen"],flush=True)
            return
        register(workers)
        if stage=="freeze":
            print(load_json(OUT/"registro.json")["size"]["chosen"],flush=True)
            return
        size = load_json(OUT/"registro.json")["size"]["chosen"]
        if stage in ("confirm","all"):
            from risk53 import policy
            policy()
            for panel in PANELS:
                run_panel(panel,size["n"],size["pairs"],workers)
                print(f"{panel}: {size['n']} vidas terminadas",flush=True)
        if stage in ("all","report"):
            from report71 import report, audit_delivery
            report()
            audit_delivery()
            print(ROOT/"RESULTS.md",flush=True)
