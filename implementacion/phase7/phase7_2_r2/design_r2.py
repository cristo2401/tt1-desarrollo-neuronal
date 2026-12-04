"""R2-only partitions, paired experimental schedules and durable compressed group records."""
import gzip
import json
import os
import tempfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from arena72 import Ticket
from base72 import digest, sha, save_json, load_json, worker_lock, atomic_text, parallel
from neurodev_galaxy2.durability import fsync_directory

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"artifacts"
R1=ROOT.parent/"phase7_2_r1"
KNOWN=("opuesta","continua","morpho")
WORLDS=(*KNOWN,"giro")
SETUPS=("libre","inactiva","unica")
ACTIONS=("reusar","copia","explorar")
ARMS=("reusar","legado_r1","regla","sin_explorar","aprendido","copia_acoplada")
CUTS=(0,4,16,32,64)
SIZES={"ajuste":128,"seleccion":48,"ensayo":32,"principal":64,"replica":64}
GROUP=4
PAIRS=8
OBS_WINDOW=4

@lru_cache(maxsize=131072)
def seed(*parts):
    raw=json.dumps(["TT1/7.2-R2",*parts],separators=(",",":")).encode()
    return int.from_bytes(sha256(raw).digest()[:8],"little")

def family(world):
    return "morpho" if world=="morpho" else "flechas"

@lru_cache(maxsize=65536)
def ticket(world,panel,league,member,stream,pair,seat):
    # Cue rules and capacity allocations are interventions on exactly the same exogenous world.
    key=(family(world),panel,league,member,stream,pair)
    return Ticket(seed(*key,"mundo"),seat,seed(*key,"actor",seat),seed(*key,"rival",seat))

def group_file(kind,world,panel,first):
    return OUT/kind/panel/world/f"{first:03d}.json.gz"

def jobs(kind,panels,worlds):
    return [(kind,w,p,i) for p in panels for w in worlds for i in range(0,SIZES[p],GROUP)]

def write_group(dest,record):
    dest.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(record,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False,prefix=".pending-") as f:
        tmp=Path(f.name)
        try:
            f.write(gzip.compress(data,compresslevel=2,mtime=0))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp,dest)
    fsync_directory(dest.parent)

def read_group(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)

def seal(path,files):
    record={os.path.relpath(p,ROOT):sha(p) for p in sorted(set(files))}
    if path.exists():
        if load_json(path)["files"]!=record:
            raise ValueError(f"El contenido difiere del sello {path}")
    else:
        save_json(path,dict(files=record),exclusive=True)

def verify(path):
    for name,expected in load_json(path)["files"].items():
        if sha(ROOT/name)!=expected:
            raise ValueError(f"El contenido cambió en {name}")

@lru_cache(maxsize=32)
def boot(n,panel):
    return np.random.default_rng(seed("IC",panel,n)).integers(n,size=(10000,n))

def interval(values,panel):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Se necesita una estimación por liga")
    lo,hi=np.quantile(x[boot(len(x),panel)].mean(1),[.025,.975])
    return [float(x.mean()),float(lo),float(hi)]
