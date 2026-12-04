from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import os
import platform
import subprocess
import sys
import numpy as np
from base72 import (ROOT,OUT,PREV,ARENA,PANELS,ARMS,BLOCKS,LENGTH,unit,seed,parallel,save_json,load_json,
                    seal,verify,digest)
from campaign72 import pilot
from league72 import fit,checkpoint
from judge72 import examine
from stats72 import precision
from handoff72 import reserve,recipe


def build_manifest(n,pairs):
    groups={}
    ids=set()
    for panel,count in (("referencias",2),("piloto",4),("precision",12),*((p,n) for p in PANELS)):
        group=[]
        for i in range(count):
            actual_pairs=pairs if panel in PANELS else 32
            stages={f'educacion_{j}':8 for j in (0,1)}
            stages.update({f'liga_{j}':48 for j in (0,1)})
            if panel!="referencias":
                stages.update({"examen_normal":actual_pairs,"examen_barreras":actual_pairs})
            if panel in PANELS:
                stages.update({"juez_readaptacion":pairs,"juez_transaccion":pairs})
                stages.update({f"practica_{q}{j}":t for q,t in (("B",16),("A",8)) for j in (0,1)})
            worlds={s:[str(seed(panel,i,"mapa",s,k)) for k in range(v)] for s,v in stages.items()}
            flat=[v for seq in worlds.values() for v in seq]
            assert len(flat)==len(set(flat)) and not ids.intersection(flat)
            ids.update(flat)
            group.append(dict(index=i,birth=[str(seed("nacimiento",panel,i,j)) for j in (0,1)],maps=worlds))
        groups[panel]=group
    old={str(int(v,16)) for seq in load_json(ARENA/"artifacts/particiones.json")["panels"].values() for v in seq}
    for path,k in ((PREV/"artifacts/particiones.json","worlds"),(PREV/"artifacts/anclas/particiones.json","seeds")):
        for rows in load_json(path)["lives"].values():
            for row in rows:
                old.update(v for seq in row[k].values() for v in seq)
    assert not old.intersection(ids)
    return dict(groups=groups,count_unique_worlds=len(ids),prior_worlds_compared=len(old))


def register(workers):
    dest=OUT/"registro_sello.json"
    if dest.exists():
        verify(dest)
        return load_json(OUT/"registro.json")
    from base71 import verify as verify_past
    verify_past(PREV/"artifacts/entrega_sello.json")
    verify_past(PREV/"artifacts/registro_sello.json")
    if not load_json(PREV/"artifacts/cierre.json")["decision_7_2_allowed"]:
        raise ValueError("falta un aprendiz verificado")
    pilot(workers)
    from risk53 import policy
    policy()
    parallel(fit,[("precision",i) for i in range(12)],workers)
    parallel(examine,[("precision",i,32) for i in range(12)],workers)
    calibration=OUT/"precision_sello.json"
    seal(calibration,[unit("precision",i)/"juicio_sello.json" for i in range(12)])
    size=precision()
    n,pairs=size["choice"]["n"],size["choice"]["pairs"]
    validation=[]
    for i in range(4):
        for first,second in ((ARMS[0],ARMS[1]),(ARMS[2],ARMS[3])):
            a,b=(checkpoint("piloto",i,k,1) for k in (first,second))
            assert a["states"]==b["states"] and a["games"]==b["games"]
            validation.append(digest(a["states"]))
    if not (OUT/"perfil.json").exists():
        subprocess.run([sys.executable,"-B",str(ROOT/"profile72.py")],check=True)
    tests=subprocess.run([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",str(ROOT/"test72.py")],
                         capture_output=True,text=True)
    if tests.returncode:
        raise RuntimeError(tests.stdout[-3500:]+tests.stderr[-500:])
    tests_summary=next(line for line in reversed(tests.stdout.splitlines()) if "passed" in line)
    pub=reserve()
    birth=recipe()
    assert not any(unit(p,0).parent.exists() for p in PANELS)
    save_json(OUT/"particiones.json",build_manifest(n,pairs))
    save_json(OUT/"registro.json",dict(precision=size,created_utc=datetime.now(timezone.utc).isoformat(),
              confirm_outputs_at_registration=0,agents=2,blocks=BLOCKS,episodes_per_block=LENGTH,
              primary="din_archivo - din_reciente, familias reservadas, bloque 12, terreno normal",
              arms=list(ARMS),test_summary=tests_summary,pilot_first_blocks=validation,
              python=sys.executable,version=platform.python_version(),numpy=np.__version__,requested_workers=workers))
    names=("PROTOCOL.md","base72.py","arena72.py","league72.py","judge72.py","reservados72.py","stats72.py","extension72.py",
           "evidence72.py","handoff72.py","run.sh","campaign72.py","profile72.py","run72.py","test72.py")
    seal(dest,[*(ROOT/k for k in names),OUT/"registro.json",OUT/"particiones.json",OUT/"perfil.json",pub,birth,
               OUT/"piloto_sello.json",calibration,OUT/"referencias_sello.json",PREV/"artifacts/registro_sello.json",
               PREV/"artifacts/entrega_sello.json",PREV/"learner71.py",PREV/"world71.py",ARENA/"arena70.py",ARENA/"policies70.py"])
    return load_json(OUT/"registro.json")


def round_stage(label,fn,jobs,ending,workers,parents):
    target=OUT/(label+"_sello.json")
    if target.exists():
        verify(target)
        return
    for file in parents: verify(file)
    clock=perf_counter()
    parallel(fn,jobs,workers)
    cost=OUT/(label+"_coste.json")
    save_json(cost,dict(seconds=perf_counter()-clock,workers=min(workers,len(jobs)),units=len(jobs)))
    seal(target,[cost,*parents,*(unit(j[0],j[1])/ending for j in jobs)])
    print(f"{label}: {len(jobs)} unidades terminadas",flush=True)


def execute(stage,workers):
    if stage=="verify":
        from report72 import verify_delivery
        verify_delivery()
        print("Entrega, sellos, nacimientos y desenlaces verificados.",flush=True)
        return
    reg=register(workers)
    size=reg["precision"]["choice"]
    n,pairs=size["n"],size["pairs"]
    print(f"Registro cerrado: {n} pares de ligas por panel, {pairs} mapas por examen.",flush=True)
    if stage=="freeze": return
    from risk53 import policy
    policy()
    units=[(p,i) for p in PANELS for i in range(n)]
    if stage in ("train","all"):
        round_stage("entrenamientos",fit,units,"entrenamiento_sello.json",workers,[OUT/"registro_sello.json"])
    if stage in ("judge","all"):
        round_stage("examenes",examine,[(p,i,pairs) for p,i in units],"juicio_sello.json",workers,[OUT/"entrenamientos_sello.json"])
        from extension72 import extra
        round_stage("extensiones",extra,[(p,i,pairs) for p,i in units],"extension_sello.json",workers,[OUT/"examenes_sello.json"])
    if stage in ("report","all"):
        from report72 import report,verify_delivery
        report(workers)
        verify_delivery()
        print(ROOT/"RESULTS.md",flush=True)
