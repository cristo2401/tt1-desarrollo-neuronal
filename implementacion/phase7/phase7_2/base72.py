"""League-local seeds, immutable manifests and a reproducible newborn with the historical genotype."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import os
import numpy as np
from base71 import digest, ci
from storage70 import sha, parallel, npz
from neurodev_galaxy2.durability import save_json, load_json, worker_lock, atomic_text
from learner71 import Life

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"artifacts"
PREV = ROOT.parent/"phase7_1"
ARENA = ROOT.parent/"phase7_0"
ARMS = ("din_reciente","din_archivo","fija_reciente","fija_archivo")
PANELS = ("principal","replica")
BLOCKS, LENGTH, WINDOW = 12, 8, 8
CUTS = (0, 4, 8, 12)
FAMILIES = ("densidad","carrera","huella","pared")
KNOWN = ("recolector","patrulla_N","patrulla_S","alternante","seguidor")


@lru_cache(maxsize=32768)
def seed(*key):
    raw=json.dumps(["TT1/7.2",*key],separators=(",",":")).encode()
    return int.from_bytes(sha256(raw).digest()[:8],"little")


def seal(path,inputs):
    rec={os.path.relpath(f,ROOT):sha(f) for f in sorted(set(inputs))}
    if path.exists():
        if load_json(path)["files"]!=rec:
            raise ValueError(f"cambió el sello {path}")
    else:
        save_json(path,dict(files=rec),exclusive=True)


def verify(path):
    for name,h in load_json(path)["files"].items():
        if sha(ROOT/name)!=h:
            raise ValueError(f"cambió el archivo {name}")


def newborn(cap, birth_seed):
    return Life("dinamico",cap,str(birth_seed),"brujula")


def boot(panel,n,reps=10000):
    return np.random.default_rng(seed("intervalos",panel)).integers(n,size=(reps,n))


def unit(panel,index):
    return OUT/"ligas"/panel/f"{index:03d}"


def block_file(home,arm,b):
    return home/arm/f"bloque_{b:02d}.json"


def score(margins):
    x=np.asarray(margins)
    return float(((x>0).mean()+.5*(x==0).mean())*100)
