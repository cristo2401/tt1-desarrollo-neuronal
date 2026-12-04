"""Diseño y estados físicos de los gemelos de activación."""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from base72 import digest,load_json,sha
from birth80 import Child
from canales83 import ArrowWorld,implant,packages
from design83 import METHODS,N,donor
from design_r3 import case,seed
from diseno81 import commit

HERE=Path(__file__).resolve().parent
OUT=HERE/"artifacts"
PREV=HERE.parent/"phase8_3"
VERSION="tt1/8.3-R1/expresion-v1"
TASKS=("arena","rotadas","alternante","directas")
CUTS=(0,8,16,24,40,64,96)
ARMS=("encendida","apagada","soporte","fija0","fija05","fija1","intercambio","soma","adulto","sin_reservorio","sin_basal","media")
PHYSICAL=("encendida","apagada","soma","adulto","sin_reservorio","sin_basal","media","fija0","fija05","fija1")
DELAY=("fija0","fija05","fija1")
FILES=("PROTOCOLO.md","run.sh","diseno.py","ensayo.py","estadistica.py","campana.py")


@dataclass(frozen=True)
class World:
    pod:int
    side:int
    rep:int
    task:str

    def address(self):
        base=f"{VERSION}/{self.pod}/{self.side}/{self.rep}/{self.task}"
        if self.task!="rotadas":
            return base
        for k in range(1024):
            addr=f"{base}/{k}"
            if case(addr,self.pod)["turn"]==(1 if self.rep==0 else 3):
                return addr
        raise ValueError("falta un mapa de la rotación prevista")

    @property
    def arrow(self):
        return self.task in ("rotadas","directas")

    @property
    def rule(self):
        return 2 if self.task=="rotadas" else 0

    @property
    def rival(self):
        return "recolector" if self.task=="arena" else "alternante"

    def birth(self):
        return seed(VERSION,"nacer",self.pod,self.side,self.rep)

    def glyph(self):
        return ArrowWorld(self.address(),self.pod,"flechas",(self.rule,),self.birth())


@lru_cache(maxsize=1)
def prior():
    return load_json(PREV/"artifacts/cierre.json")["files"]


def inherit(p,m,s):
    g,cp=donor(p,m,s)
    path=PREV/"artifacts/canales"/f"l{p:02d}"/m/"canales.json"
    assert sha(path)==prior()[str(path.relative_to(PREV))]
    log=load_json(path)["parents"][s]
    i=log["selected"]
    src,payload=packages(Child.rehydrate(cp))[i]
    assert src==log["ids"][i] and sha256(payload).hexdigest()==log["packet_sha"][i]
    assert log["parent"]==digest(cp) and digest(log["genome"])==digest(g.to_dict())
    return g,cp,payload


def express(g,natal,payload,alpha):
    if alpha not in (0.,.5,1.) or len(payload)!=128:
        raise ValueError("multiplicador o paquete incompatible")
    return implant(Child(g,natal),(alpha*np.frombuffer(payload,"<f8")).astype("<f8").tobytes())


def bodies(g,cp,packet,w):
    snap=deepcopy(cp)
    snap.update(genome=g.to_dict(),birth_seed=w.birth())
    snap["phenotype"]["member"]["identity"]=str(w.birth())
    full=Child.rehydrate(snap)
    adult=Child.rehydrate(snap)
    v=np.frombuffer(packet,"<f8").reshape(8,2)
    member=adult.member
    member.new_source=member.born_at=-1
    member.reference.fill(0)
    for i,h in enumerate(member.body.heads):
        h.common.fill(0)
        for k in h.live:
            h.live[k]=v[:,i].copy()
        for k in h.cold:
            h.cold[k]=v[:,i].tobytes()
        h.check()
    no_memory=Child.rehydrate(adult.sealed())
    no_memory.member.memory=[]
    no_memory.member.seen=0
    no_base=Child.rehydrate(adult.sealed())
    no_base.member.base.fill(0)
    newborn=lambda a:express(g,w.birth(),packet,a)
    return [newborn(1),newborn(0),full,adult,no_memory,no_base,newborn(.5),newborn(0),newborn(.5),newborn(1)]


def register():
    return commit(OUT/"registro.json",dict(version=VERSION,previous=sha(PREV/"artifacts/cierre.json"),
                  sources={x:sha(HERE/x) for x in FILES},tasks=TASKS,arms=ARMS,units=N))


def registry():
    r=load_json(OUT/"registro.json")
    if r["previous"]!=sha(PREV/"artifacts/cierre.json") or r["sources"]!={x:sha(HERE/x) for x in FILES}:
        raise ValueError("el registro no coincide con las fuentes")
    return sha(OUT/"registro.json")
