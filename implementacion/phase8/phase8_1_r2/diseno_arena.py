"""Direcciones públicas e independientes de la arena y del cuerpo."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from arena72 import Ticket, ticket
from base72 import sha
from design_r3 import seed
from diseno81 import SIZE, commit
from diseno_r1 import subjects

HERE = Path(__file__).resolve().parent
OUT = HERE/"artifacts"
PREV = HERE.parent/"phase8_1_r1"
VERSION = "TT1/8.1-R2/arena-v1"
PANEL_REPS = {"diagnostico":2,"confirmacion_0":4,"confirmacion_1":4}


def key(*parts):
    return seed(VERSION,*parts)


def genes(run):
    return subjects(run)[SIZE:]


def tie(panel,run):
    return np.random.default_rng(key("empate",panel,run)).permutation(SIZE)


@dataclass(frozen=True)
class Cell:
    panel:str
    run:int
    rep:int
    layout:int
    action:int
    order:int

    def space(self,role,level):
        return f"{VERSION}/{self.panel}/{self.run}/{self.rep}/{role}/{level}"

    def birth(self,level):
        return key(self.space("natal",level))

    def tasks(self):
        back = (self.run+self.rep)%2
        return (self.order,1-self.order,2,back,1-back)

    def streams(self):
        return (self.order,1-self.order,2,3,4)

    def home(self):
        return OUT/self.panel/f"r{self.run}"/f"b{self.rep}"/f"m{self.layout}a{self.action}o{self.order}"

    def controls(self):
        return self.layout==self.action==0 and self.order==self.rep%2


@lru_cache(maxsize=16384)
def practice_tickets(map_name,action_name,stream,task,component):
    where = ("practica",component,stream,-1,task)
    batch = []
    for pair in range(48):
        for seat in range(2):
            terrain = ticket(map_name,0,where,pair,seat)
            moves = ticket(action_name,0,where,pair,seat)
            batch.append(Ticket(terrain.world,seat,moves.actor,moves.rival))
    return tuple(batch)


def register():
    from informe_r1 import verify
    verify()
    names = ("PROTOCOLO.md","run.sh","medidas_arena.py","diseno_arena.py","historial_arena.py",
             "simular_arena.py","efectos_arena.py","campana_arena.py")
    current = {n:sha(HERE/n) for n in names}
    initial = dict(current)
    for name in ("efectos_arena.py","diseno_arena.py"):
        initial[name] = sha(HERE/"registro_tecnico"/(name+".txt"))
    stamp = commit(OUT/"registro.json",dict(prev=sha(PREV/"artifacts/cierre.json"),
                  archive=sha(OUT/"archivo.json"),sources=initial,
                  panels=PANEL_REPS,genomes=[[g.genome_hash for g in genes(r)] for r in range(6)],
                  version=VERSION))
    commit(OUT/"registro_estadistico.json",dict(original=stamp,sources=current,
           note=sha(HERE/"registro_tecnico/NOTA.md")))
    return stamp
