"""Contrato del piloto, direcciones públicas, genomas y fuentes históricas identificadas."""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from arena72 import freeze
from base72 import digest, load_json, sha
from birth80 import Child, RATE, MARGIN, descendiente, genome_for
from design_r2 import read_group
from design_r3 import seed
from diseno81 import alleles, commit
from evolucion81 import reflect
from neurodev_phase4.genome.representation import TypedGenome

HERE = Path(__file__).resolve().parent
OUT = HERE/"artifacts"
PREV = HERE.parent/"phase8_1_r4"
OLD7 = HERE.parents[1]/"phase7"/"phase7_2"
VERSION = "TT1/8.2/piloto-coevolucion-v1"
N, SIZE, ROUNDS = 16, 8, 3
METHODS = ("fijo","reciente","liga","diversa","donante","por_tasa","tasa_fija","sin_reactivar")
DONOR = "liga_fuente"
CUTS = (0,8,24,48,96)
PROBES = ("patrulla_N","patrulla_S","azar")
SPECIAL = "recolector"
EXTERIOR = ("ronda_N","seguidor","externa_0","cauta_S","alternante","externa_1")
FIELDS = ("area","curriculo","natal","temprana","terminal","retencion","tiempo","alcanza","peor")
NODES = (("reciente",0),("reciente",1),("reciente",2),("liga",1),("liga",2),("diversa",2),
         ("fijo",2),("donante",2),("por_tasa",2),("tasa_fija",2),("sin_reactivar",2))


def key(*parts):
    return seed(VERSION,*parts)


def rng(*parts):
    return np.random.default_rng(key(*parts))


def genesis(pod, side, method):
    source = "externa" if method == DONOR else "local"
    r = rng("fundacion",pod,side,source)
    ancestor = replace(genome_for("fundador"),genome_id=f"82/{source}/{pod}/{side}",lineage_id=f"82/{source}/{pod}/{side}")
    rate = np.array([-1.,-.8,-.55,-.25,0.,.25,.65,1.])
    interior = [1,2,3,5,6]
    rate[interior] += r.uniform(-.08,.08,len(interior))
    margin = np.zeros(SIZE)
    margin[[0,1,2,3,5,6,7]] = r.permutation([-1.,-.65,-.33,0.,.33,.65,1.])
    return [alleles(ancestor, -1. if method=="tasa_fija" else rate[j], 0. if method=="tasa_fija" else margin[j],
                    f"{ancestor.genome_id}/{method}/0/{i}",1,"INICIAL") for i,j in enumerate(r.permutation(SIZE))]


def rank(pod,side,method,g,genes,scores):
    src = "externa" if method==DONOR else "local"
    ties = rng("empate",pod,side,src,g).permutation(SIZE)
    if method=="por_tasa":
        return sorted(range(SIZE),key=lambda i:(genes[i].values[RATE],ties[i]))
    return sorted(range(SIZE),key=lambda i:(max(0,40-scores[i,5]),-scores[i,1],ties[i]))


def breed(pod,side,method,g,parents):
    src = "externa" if method==DONOR else "local"
    common = rng("orden_parental",pod,side,src,g).permutation(SIZE)
    parents = sorted(parents,key=lambda item:common[item[0]])
    newborns, links = [], []
    for i, draw in enumerate(rng("hijos",pod,side,src,g).permutation(SIZE)):
        slot, mature = parents[int(draw)%2]
        clean = descendiente(mature,key("transmision",pod,side,src,g,i))
        assert mature.member.age==480 and clean.member.age==0 and not clean.cards.rows and not clean.member.memory
        assert all(not h.common.any() and not h.live[0].any() and not h.cold for h in clean.member.body.heads)
        v = [clean.genome.values[k] for k in (RATE,MARGIN)]
        noise = rng("innovacion",pod,side,src,g,int(draw)).normal(0,[.3,.45])
        change = draw>=2 and method!="tasa_fija"
        new = [reflect(x+d) for x,d in zip(v,noise,strict=True)] if change else v
        child = alleles(mature.genome,*new,f"82/{src}/{pod}/{side}/{method}/{g+1}/{i}",
                        clean.genome.generation,"MUTACION" if change else "TRANSMISION")
        newborns.append(child.to_dict())
        links.append(dict(parent=slot, checkpoint=digest(mature.sealed()), inherited=clean.genome.genome_hash,
                          raw_draw=int(draw), noise=noise.tolist() if change else [0.,0.]))
    return newborns,links


@dataclass(frozen=True)
class World:
    stage: str
    pod: int
    gen: int
    side: int
    rep: int

    def address(self):
        return f"{VERSION}/{self.stage}/{self.pod}/{self.gen}/{self.side}/{self.rep}"

    def birth(self):
        return key(self.address(),"natal")

    def visits(self):
        a=(self.rep+self.side+self.pod)%2
        b=(self.rep//2+self.side+self.pod)%2
        return (a,1-a,2,b,1-b)


def home(pod,method,g):
    return OUT/"evolucion"/f"g{g}"/f"l{pod:02d}"/method


def outside_home(pod,method,g):
    return OUT/"exterior"/f"l{pod:02d}"/f"{method}_g{g}"


def finished(pod,method,g):
    return load_json(home(pod,method,g)/"seleccion.json")


def source(model, ident, pod, side, g, slot):
    return dict(model=model, id=ident, sha=digest(model), pod=pod, side=side, generation=g, slot=slot)


@lru_cache(maxsize=1)
def victors():
    return load_json(PREV/"artifacts/cierre.json")["files"]


@lru_cache(maxsize=128)
def founding_bank(pod,side):
    folder=PREV/"artifacts"/"exterior_a"/f"l{pod:03d}"/f"w0o{side}"
    summary=folder/"resumen.json"
    assert sha(summary)==victors()[str(summary.relative_to(PREV))]
    slot=load_json(summary)["index"]["ref/fundador"]
    roster=[]
    for i,b in enumerate((2,4)):
        path=folder/f"b{b}.json.gz"
        assert sha(path)==victors()[str(path.relative_to(PREV))]
        cp=read_group(path)["rows"][slot]["checkpoint"]
        row=source(freeze(Child.rehydrate(cp).member),f"inicial/{pod}/{side}/{i}",pod,side,-1,i)
        row.update(prior=str(path.relative_to(PREV)), file_sha=sha(path))
        roster.append(row)
    return roster


@lru_cache(maxsize=1)
def judges():
    values={s:s for s in EXTERIOR if not s.startswith("externa")}
    sealed=load_json(OLD7/"artifacts/referencias_sello.json")["files"]
    for i in (0,1):
        folder=OLD7/"artifacts/ligas/referencias"/f"{i:03d}"
        path=folder/"din_reciente/bloque_12.json"
        parent=folder/"entrenamiento_sello.json"
        assert sha(parent)==sealed[str(parent.relative_to(OLD7))]
        assert sha(path)==load_json(parent)["files"][str(path.relative_to(OLD7))]
        values[f"externa_{i}"]=load_json(path)["views"][i]
    return values


def register():
    from informe_r4 import verify
    verify()
    files=("run.sh","PROTOCOLO.md","design82.py","motor82.py","league82.py","judge82.py","stats82.py","campana82.py")
    return commit(OUT/"registro.json",dict(previous=sha(PREV/"artifacts/cierre.json"),version=VERSION,
                  files={f:sha(HERE/f) for f in files},methods=METHODS,units=N,generations=ROUNDS,
                  founders=[[[(r["id"],r["sha"],r["file_sha"]) for r in founding_bank(p,s)] for s in (0,1)] for p in range(N)],
                  exterior={name:digest(model) for name,model in judges().items()},nodes=NODES,fields=FIELDS))


def registry():
    path=OUT/"registro.json"
    r=load_json(path)
    if sha(PREV/"artifacts/cierre.json")!=r["previous"] or any(sha(HERE/k)!=v for k,v in r["files"].items()):
        raise ValueError("la campaña discrepa del protocolo registrado")
    return sha(path)
