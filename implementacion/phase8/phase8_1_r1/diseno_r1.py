"""Familias de mundos cruzados, genomas congelados y direcciones de experimentación."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from base72 import digest, load_json, sha
from design_r3 import case, seed
from diseno81 import BANKS, RUNS, SIZE, World, commit
from evolucion81 import generation_file
from neurodev_phase4.genome.representation import TypedGenome

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
PREV = HERE.parent / "phase8_1"
VERSION = "tt1-8.1-r1-v1"
STAGES = ("desarrollo", "confirmacion")
MAPS = 4
COHORTS = (0, 3)
FLOORS = {"flechas": 10., "morpho": 40.}


def key(*parts):
    return seed(VERSION, *parts)


@lru_cache(maxsize=1024)
def canonical(stage, panel, run, rep, bank):
    if stage not in (*STAGES, "prueba", "evolucion", "exterior") or bank not in BANKS or rep < 0:
        raise ValueError("dirección de mundo inválida")
    address = f"{VERSION}/{stage}/{panel}/{run}/{rep}/{bank}"
    # La asignación se fija sin usar una trayectoria ni observar el marcador.
    first_return = (rep + run + int(bank == "morpho") + key(stage, panel, "orientacion") % 2) % 2
    unit = next(i for i in range(32) if case(address, i)["order"][3] == ("A", "B")[first_return])
    return World(address, unit, bank, (0, 1, 2, first_return, 1-first_return), key(address, unit, "nacer"))


def chronological(w, order):
    if order not in (0, 1):
        raise ValueError("orden desconocido")
    return replace(w, order=(order, 1-order, *w.order[2:]))


def stream_indices(order):
    if order not in (0, 1):
        raise ValueError("orden desconocido")
    return (order, 1-order, 2, 3, 4)


def subjects(run):
    """Las posiciones conservan su multiplicidad y el mismo orden en todos los mundos."""
    return [TypedGenome.from_dict(g) for gen in COHORTS
            for g in load_json(generation_file(run, "curva", gen))["genomes"]]


def group_home(stage, panel, run, rep, bank, order):
    return OUT / stage / f"p{panel}" / f"r{run}" / bank / f"m{rep}" / f"o{order}"


def register():
    from informe81 import verify
    verify()
    cal = load_json(PREV / "artifacts/calibracion.json")
    if cal["floors"] != FLOORS or cal["mode"] != "parcial":
        raise ValueError("los controles difieren de 8.1")
    files = ("PROTOCOLO.md", "run.sh", "campana_r1.py", "diseno_r1.py", "banco_r1.py", "fiabilidad_r1.py")
    current = {f:sha(HERE/f) for f in files}
    original = dict(current)
    for name in ("banco_r1.py", "diseno_r1.py"):
        original[name] = sha(HERE/"registro_tecnico"/(name+".txt"))
    record = dict(predecessor=sha(PREV/"artifacts/cierre.json"), code=original,
                  source={f"{r}/g{g}":sha(generation_file(r,"curva",g)) for r in RUNS for g in COHORTS},
                  pools={str(r):[g.genome_hash for g in subjects(r)] for r in RUNS}, maps=MAPS,
                  size=SIZE, stages=list(STAGES), floors=FLOORS, version=VERSION)
    first = commit(OUT/"registro.json", record)
    amendment = dict(original=first, code=current, note=sha(HERE/"INCIDENCIA.md"),
                     completed=sha(HERE/"registro_tecnico/primeros_lotes.json"))
    return commit(OUT/"registro_implementacion.json", amendment)
