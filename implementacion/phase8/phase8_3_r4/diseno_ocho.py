"""Diseño sellado de la última comparación pública de herencia somática."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from base72 import load_json, sha
from design_r3 import case, seed
from diseno81 import commit
from diseno_progreso import METHODS, N, TASKS, World as PreviousWorld, advantage, express, inherit
from diseno_progreso import policies as previous_policies
from juegos import choose

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"phase8_3_r3"
OUT = HERE/"artifacts"
VERSION = "tt1/8.3-R4/ocho-v1"
CUTS = (0,2,4,6,8,12,16,24,40,64,96)
ARMS = ("r4","r2","apagada","encendida","inicial8","posterior8","r3","forzar0","forzar1","binaria4")
METRICS = ("area","final","area16")
FILES = ("PROTOCOLO.md","diseno_ocho.py","vidas_ocho.py","analisis_ocho.py","campana_r4.py","run.sh")


class World(PreviousWorld):
    def birth(self):
        return seed(VERSION,"natal",self.pod,self.side,self.rep)

    @lru_cache(maxsize=8192)
    def address(self):
        base = f"{VERSION}/{self.pod}/{self.side}/{self.rep}/{self.scenario}"
        if self.scenario=="rotadas":
            for i in range(1024):
                candidate=f"{base}/{i}"
                if case(candidate,self.pod)["turn"]==(1 if self.rep%2==0 else 3):
                    return candidate
            raise ValueError("falta la rotación solicitada")
        return base

    @lru_cache(maxsize=8192)
    def labels(self):
        if self.scenario in ("rotadas","directas"):
            return super().labels()
        # Una biyección común a las cuatro réplicas mantiene el equilibrio por símbolo.
        relabel=np.random.default_rng(seed(VERSION,"permutacion",self.pod,self.side,self.scenario)).permutation(4)
        original=np.asarray(super().labels())
        labels=np.empty(4,dtype=int)
        labels[relabel]=relabel[original]
        return tuple(map(int,labels))


def decide(online, held):
    initial, posterior = advantage(online), advantage(held)
    return int(initial+4*(posterior-initial)>0)


def policies(online, held, frozen, reread):
    initial, posterior = advantage(online), advantage(held)
    return dict(r4=(8,decide(online,held)), r2=(4,choose(frozen)), apagada=(0,0), encendida=(0,1),
                inicial8=(8,int(initial>0)), posterior8=(8,int(posterior>0)),
                r3=previous_policies(frozen,reread)["adaptativa"],
                forzar0=(8,0), forzar1=(8,1), binaria4=(4,int(advantage(frozen)>0)))


def register():
    return commit(OUT/"registro.json",dict(previous=sha(PREV/"artifacts/cierre.json"),version=VERSION,
                  tasks=TASKS,arms=ARMS,sources={f:sha(HERE/f) for f in FILES}))


def registry():
    r=load_json(OUT/"registro.json")
    if r["sources"]!={f:sha(HERE/f) for f in FILES} or r["previous"]!=sha(PREV/"artifacts/cierre.json"):
        raise ValueError("el registro R4 cambió")
    return sha(OUT/"registro.json")
