"""Diseño, direcciones de azar y verificación de registros de la etapa."""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from base72 import digest, load_json, save_json, sha
from birth80 import MARGIN, RATE, decode, genome_for
from design_r3 import case, seed

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
PREV = HERE.parent / "phase8_0"
ARMS = ("curva", "terminal", "deriva", "solo_tasa", "aleatoria")
BANKS = ("flechas", "morpho")
RUNS = tuple(range(6))
GENERATIONS = 4
SIZE = 8
CUTS = (0, 4, 8, 16, 24, 32, 48, 64, 96)
VERSION = "tt1-phase8.1-v1"


def key(*parts):
    return seed(VERSION, *parts)


def rng(*parts):
    return np.random.default_rng(key(*parts))


@dataclass(frozen=True)
class World:
    panel: str
    unit: int
    bank: str
    order: tuple
    birth_seed: int


@lru_cache(maxsize=256)
def world(stage, run, generation, bank, mirror=0):
    if bank not in BANKS or stage not in ("calibracion", "seleccion", "exterior", "prueba"):
        raise ValueError("mundo desconocido")
    if stage != "seleccion" and generation != 0:
        raise ValueError("los mundos de evaluación deben ser los mismos para todas las generaciones")
    panel = f"{VERSION}/{stage}/{run}/{generation}/{bank}/{mirror}"
    first = mirror if stage == "exterior" else (run + generation + int(bank == "morpho")) % 2
    target = ("A", "B")[first]
    unit = next(i for i in range(32) if case(panel, i)["order"][0] == target)
    order = tuple("ABC".index(t) for t in case(panel, unit)["order"])
    return World(panel, unit, bank, order, key(panel, unit, "nacer"))


def alleles(parent, rate, margin, ident, generation, operation):
    vals = list(parent.values)
    vals[RATE], vals[MARGIN] = float(rate), float(margin)
    genome = replace(parent, genome_id=ident, generation=generation, values=tuple(vals),
                     parent_ids=(parent.genome_id,), birth_operation=operation)
    decode(genome)
    return genome


def founder(run):
    neutral = genome_for("fundador")
    return replace(neutral, genome_id=f"r{run}/R4", lineage_id=f"r{run}")


def commit(path, value):
    if path.exists():
        if digest(load_json(path)) != digest(value):
            raise ValueError(f"registro incompatible con {path}")
    else:
        save_json(path, value, exclusive=True)
    return sha(path)
