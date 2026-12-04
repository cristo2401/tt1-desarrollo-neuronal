from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from neurodev_galaxy2.durability import save_json, load_json, worker_lock
from storage70 import sha, parallel, npz
from world71 import seed

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
ARENA = ROOT.parent / "phase7_0"
GALAXY = ROOT.parents[1]/"phase5_GALAXY"/"galaxy_5"
PANELS = ("principal", "replica")
ARMS = ("dinamico", "congelado", "anatomia", "banco", "expuesto_C")


def digest(v):
    return sha256(json.dumps(v, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def seal(path, files):
    record = {os.path.relpath(p, ROOT): sha(p) for p in sorted(set(files))}
    if path.exists():
        if load_json(path)["files"] != record:
            raise ValueError(f"cambió el sello {path}")
    else:
        save_json(path, dict(files=record), exclusive=True)


def verify(path):
    for name, value in load_json(path)["files"].items():
        if sha(ROOT / name) != value:
            raise ValueError(f"cambió {name}")


def ci(v, draws):
    x = np.asarray(v, float)
    reps = x[draws].mean(axis=1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(reps, .025)), hi=float(np.quantile(reps, .975)))


def bootstrap(panel, n, reps=10000):
    return np.random.default_rng(seed("bootstrap", panel)).integers(n, size=(reps, n))
