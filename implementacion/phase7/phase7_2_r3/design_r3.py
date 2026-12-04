"""Independent league seeds, counterbalanced public contexts and signed experimental partitions."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from base72 import digest,sha,save_json,load_json,worker_lock,atomic_text,parallel
from design_r2 import write_group,read_group

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"artifacts"
R2=ROOT.parent/"phase7_2_r2"
HORIZON=96
GROUP=4
N=128
PANELS=("principal","replica")
TASKS=("A","B","C")
ARMS=("reusar","integrado")
CAPS=(1,2)
CUTS=(0,4,16,32,64,HORIZON)
PAIRS=24
MASTERY=75.
TOL=3.

@lru_cache(maxsize=196608)
def seed(*parts):
    data=json.dumps(["TT1/7.2-R3",*parts],separators=(",",":")).encode()
    return int.from_bytes(sha256(data).digest()[:8],"little")

@lru_cache(maxsize=128)
def permutation(panel,batch):
    return tuple(map(int,np.random.default_rng(seed(panel,"equilibrio",batch)).permutation(32)))

@lru_cache(maxsize=2048)
def case(panel,league):
    code=permutation(panel,league//32)[league%32]
    first=("B","A") if code&1 else ("A","B")
    returns=("B","A") if code&2 else ("A","B")
    return dict(order=(*first,"C",*returns),turn=3 if code&4 else 1,
                flip=bool(code&8),near="B" if code&16 else "A",cell=code)

def keys(first):
    return [(i,cap,arm,j) for i in range(first,first+GROUP) for cap in CAPS for arm in ARMS for j in range(2)]

def blockfile(panel,first,block):
    return OUT/"ligas"/panel/f"{first:03d}"/f"bloque_{block+1}.json.gz"

def receipt(path):
    return path.with_suffix(".sha.json")

def seal(dest,inputs):
    files={os.path.relpath(p,ROOT):sha(p) for p in sorted(set(inputs))}
    if dest.exists():
        if load_json(dest)["files"]!=files:
            raise ValueError(f"el contenido difiere del sello {dest}")
    else:
        save_json(dest,dict(files=files),exclusive=True)

def verify(dest):
    for name,h in load_json(dest)["files"].items():
        if sha(ROOT/name)!=h:
            raise ValueError(f"cambió {name}")
