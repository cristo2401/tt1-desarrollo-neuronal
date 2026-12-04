"""Split names are part of every world, move, exam, birth and branching seed."""
from pathlib import Path
import os
from design_r3 import (GROUP,HORIZON,PAIRS,CUTS,TASKS,MASTERY,TOL,case,seed,sha,digest,
                       read_group,write_group,receipt,save_json,load_json,parallel,worker_lock,atomic_text)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"artifacts"
R3=ROOT.parent/"phase7_2_r3"
HELD=("principal","replica")
SIZES={"piloto":4,"desarrollo":96,"calibracion":64,"principal":128,"replica":128}
# Relative weight for loss on other skills, and minimum advantage in points to wake.
CONFIGS={"acceso":(.50,1.),"equilibrio":(1.,2.),"proteccion":(1.5,4.)}
ARMS=("r3","siempre","siempre_cambio","sin_reactivar","selectivo")
ROLL=8

def world(split):
    return "r4_"+split

def arms(split):
    if split in ("desarrollo","piloto"):
        return ("muestreo",)
    if split=="calibracion":
        return ("r3",*CONFIGS)
    return ARMS

def keys(split,first):
    return [(i,2,a,j) for i in range(first,first+GROUP) for a in arms(split) for j in (0,1)]

def blockfile(split,first,b):
    return OUT/"ligas"/split/f"{first:03d}"/f"bloque_{b+1}.json.gz"

def seal(path,inputs):
    contents={os.path.relpath(p,ROOT):sha(p) for p in sorted(set(inputs))}
    if path.exists():
        if load_json(path)["files"]!=contents:
            raise ValueError(f"cambió un componente de {path}")
    else:
        save_json(path,dict(files=contents),exclusive=True)

def verify(path):
    for f,h in load_json(path)["files"].items():
        if sha(ROOT/f)!=h:
            raise ValueError(f"archivo diferente al registrado: {f}")
