"""Procedencia, intercambios recíprocos y vecindades de mutación emparejadas."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from base72 import digest, load_json, sha
from birth80 import RATE, MARGIN, genome_for
from design82 import SIZE, TypedGenome, genesis, home
from design_r2 import read_group
from design_r3 import seed
from diseno81 import alleles, commit
from evolucion81 import reflect

HERE=Path(__file__).resolve().parent
OUT=HERE/"artifacts"
PREV=HERE.parent/"phase8_2"
VERSION="tt1/8.3/herencia-v1"
METHODS=("reciente","por_tasa","fijo")
N=16
MUTANTS=6
FILES=("PROTOCOLO.md","run.sh","design83.py","genes83.py","canales83.py","stats83.py","campana83.py")


def key(*items):
    return seed(VERSION,*items)


def rng(*items):
    return np.random.default_rng(key(*items))


@lru_cache(maxsize=1)
def previous_files():
    return load_json(PREV/"artifacts/cierre.json")["files"]


def checked(path):
    if previous_files()[str(path.relative_to(PREV))]!=sha(path):
        raise ValueError(f"la fuente sellada cambió {path}")
    return path


@lru_cache(maxsize=96)
def history(p,m,g):
    return load_json(checked(home(p,m,g)/"seleccion.json"))["sides"]


def lineage(p,m,s,j):
    path=[]
    for g in (2,1,0):
        side=history(p,m,g)[s]
        child=TypedGenome.from_dict(side["offspring"][j])
        link=side["links"][j]
        parent=link["parent"]
        origin=(genesis(p,s,m)[parent] if g==0 else TypedGenome.from_dict(history(p,m,g-1)[s]["offspring"][parent]))
        assert child.parent_ids==(origin.genome_id,) and link["inherited"]==origin.genome_hash
        path.append([child.genome_id,origin.genome_id,link["checkpoint"]])
        j=parent
    return origin,path


def allelic(g,r,h,label):
    return alleles(g,r,h,g.genome_id+"/"+label,g.generation,"INTERVENCION")


def roster(p,m,s):
    founder=genome_for("fundador")
    genes=[]
    indices={}
    lookup={}
    pedigrees={}
    def insert(label,g):
        if g.genome_hash not in lookup:
            lookup[g.genome_hash]=len(genes)
            genes.append(g)
        indices[label]=lookup[g.genome_hash]
    sample=sorted(map(int,rng("plazas",p,s).choice(SIZE,2,replace=False)))
    for j,raw in enumerate(history(p,m,2)[s]["offspring"]):
        child=TypedGenome.from_dict(raw)
        r,h=child.values[RATE],child.values[MARGIN]
        for name,x,y in (("11",r,h),("10",r,0.),("01",0.,h),("00",0.,0.)):
            direct=allelic(child,x,y,"restitucion"+name)
            reciprocal=allelic(founder,x,y,"implante"+name)
            assert direct.values==reciprocal.values
            insert(f"f/{j}/{name}",child if name=="11" else direct)
            insert(f"i/{j}/{name}",reciprocal)
        if j not in sample:
            continue
        anc,path=lineage(p,m,s,j)
        pedigrees[str(j)]=path
        deviations=rng("innovaciones",p,s,j).normal(0,[.3,.45],size=(MUTANTS,2))
        for epoch,base in (("G0",anc),("G3",child)):
            insert(f"v/{j}/{epoch}/base",base)
            for k,(dr,dh) in enumerate(deviations):
                v=allelic(base,reflect(base.values[RATE]+dr),reflect(base.values[MARGIN]+dh),str(k))
                insert(f"v/{j}/{epoch}/{k}",v)
    return genes,indices,pedigrees


def donor(p,m,s):
    side=history(p,m,2)[s]
    slots=[j for j,row in enumerate(side["links"]) if row["raw_draw"]<2]
    j=int(rng("donante",p,s).choice(slots))
    gene=TypedGenome.from_dict(side["offspring"][j])
    link=side["links"][j]
    rows=read_group(checked(home(p,m,2)/"b4.json.gz"))["rows"]
    cp=rows[s*4*SIZE+link["parent"]]["checkpoint"]
    assert digest(cp)==link["checkpoint"] and gene.genome_hash==cp["genome"]["genome_hash"]
    return gene,cp


def register():
    return commit(OUT/"registro.json",dict(previous=sha(PREV/"artifacts/cierre.json"),version=VERSION,
                  sources={f:sha(HERE/f) for f in FILES},replicas=N,methods=METHODS))


def registry():
    stamp=load_json(OUT/"registro.json")
    assert stamp["previous"]==sha(PREV/"artifacts/cierre.json") and stamp["sources"]=={f:sha(HERE/f) for f in FILES}
    return sha(OUT/"registro.json")
