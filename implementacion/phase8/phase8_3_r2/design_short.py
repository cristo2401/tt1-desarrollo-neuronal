"""Contrato de R2, mundos públicos y controles físicos."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from base72 import load_json,sha
from birth80 import Child
from design_r3 import case,seed
from diseno import METHODS,N,World as PriorWorld,bodies,express,inherit
from diseno81 import commit
from cues_r3 import context

HERE=Path(__file__).resolve().parent
OUT=HERE/"artifacts"
PREV=HERE.parent/"phase8_3_r1"
V="tt1/8.3-R2/soporte4-v1"
TASKS=("arena","rotadas","una","dos","directas","alternante")
CUTS=(0,4,8,16,24,40,64,96)
ALPHAS=(0.,.5,1.)
DELAYS=(0,4,16)
ADULT=("adulto","unificada","educativo","educativo_unificada")
ARMS=("corto","largo","espera","binario","off","mitad","on","c0","c05","c1","l0","l05","l1")
METRICS=("area","terminal","area16","pos4","pos16")
FILES=("PROTOCOLO.md","run.sh","design_short.py","juegos.py","vidas.py","stats_short.py","campana_r2.py")


class World(PriorWorld):
    @lru_cache(maxsize=4096)
    def address(self):
        base=f"{V}/{self.pod}/{self.side}/{self.rep}/{self.task}"
        if self.task=="rotadas":
            for k in range(1024):
                addr=f"{base}/{k}"
                if case(addr,self.pod)["turn"]==(1 if self.rep%2==0 else 3):
                    return addr
            raise ValueError("no se pudo equilibrar el giro")
        return base

    @property
    def arrow(self):
        return self.task not in ("arena","alternante")

    @property
    def rule(self):
        return 0 if self.task=="directas" else 2

    def birth(self):
        return seed(V,"natal",self.pod,self.side,self.rep)

    @lru_cache(maxsize=4096)
    def labels(self):
        if self.task not in ("una","dos"):
            return tuple(map(int,context(self.address(),self.pod)[2][self.rule]))
        perm=np.random.default_rng(seed(V,"orientaciones",self.pod,self.side)).permutation(4)
        ordered=np.roll(perm,-self.rep)
        count=1 if self.task=="una" else 2
        movable=ordered[count:]
        target=np.arange(4)
        target[movable]=np.roll(movable,1 if self.rep%2==0 else -1)
        return tuple(map(int,target))


def adult_twins(w,g,cp,packet):
    native=bodies(g,cp,packet,w)[3]
    twins=[Child.rehydrate(native.sealed()) for _ in ADULT]
    _,_,slot,tags=native.member.views()
    serving_tag=tags[slot]
    changed=False
    for j in (1,3):
        for h in twins[j].member.body.heads:
            target=h.routes[serving_tag]
            assert target in h.live
            for tag in list(h.routes):
                changed|=h.routes[tag]!=target
                h.routes[tag]=target
            h.check()
    return twins,bool(changed)


def register():
    return commit(OUT/"registro.json",dict(previous=sha(PREV/"artifacts/cierre.json"),version=V,
                  files={f:sha(HERE/f) for f in FILES},units=N,tasks=TASKS,arms=ARMS))


def registry():
    obj=load_json(OUT/"registro.json")
    assert obj["previous"]==sha(PREV/"artifacts/cierre.json") and obj["files"]=={f:sha(HERE/f) for f in FILES}
    return sha(OUT/"registro.json")
