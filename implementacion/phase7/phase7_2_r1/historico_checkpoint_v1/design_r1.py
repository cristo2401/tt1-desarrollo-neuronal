"""Independent schedules, experimental units and immutable content-addressed receipts."""
import json
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from arena72 import Ticket
from base72 import digest, sha, save_json, load_json, worker_lock, atomic_text, parallel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
GAMES = ("morpho", "consigna")
CUTS = (0, 4, 16, 32, 64)
ACTIONS = ("reusar", "r13", "gradual")
TWINS = (*ACTIONS, "brusca", "copia", "solo_ruta", "reconectar")
LEAGUE_ARMS = (*ACTIONS, "aprendido")
PANELS = {"desarrollo": 96, "seleccion": 32, "principal": 48, "replica": 48}
GROUP = 4
PAIRS = 8
WARM = 48
RAMP = 16

@lru_cache(maxsize=131072)
def seed(*address):
    encoded = json.dumps(["TT1/7.2-R1", *address], separators=(",", ":")).encode()
    return int.from_bytes(sha256(encoded).digest()[:8], "little")

def ticket(game, panel, league, member, stream, pair, seat):
    key = (game, panel, int(league), int(member), stream, int(pair))
    return Ticket(seed(*key, "mundo"), int(seat), seed(*key, "actor", int(seat)), seed(*key, "rival", int(seat)))

def path(kind, game, panel, first):
    return OUT / kind / panel / game / f"{first:03d}.json"

def seal(file, inputs):
    hashes = {os.path.relpath(f, ROOT): sha(f) for f in sorted(set(inputs))}
    if file.exists():
        if load_json(file)["files"] != hashes:
            raise ValueError(f"el contenido difiere del registro {file}")
    else:
        save_json(file, {"files": hashes}, exclusive=True)

def verify(file):
    for name, expected in load_json(file)["files"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"el hash difiere para {name}")

def band(values, key="comparacion"):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("se requiere una medida finita por liga")
    draws = boot(len(x), key)
    lo, hi = np.quantile(x[draws].mean(axis=1), [.025, .975])
    return [float(x.mean()), float(lo), float(hi)]

@lru_cache(maxsize=32)
def boot(n, key):
    return np.random.default_rng(seed("intervalo", key, n)).integers(n, size=(10000,n))
