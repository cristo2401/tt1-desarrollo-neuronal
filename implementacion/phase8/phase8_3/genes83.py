"""Vidas de gemelos y lectura conductual en observaciones idénticas."""
from itertools import combinations, product
import numpy as np
from arena72 import play
from base72 import digest,sha
from banks80 import view
from birth80 import Child,genome_for
from design82 import World
from design_r2 import read_group
from diseno81 import commit
from judge82 import public_set
from learner71 import COMPASS,distribution
from motor82 import Unit, inputs, run_lives
from design83 import MUTANTS,OUT,VERSION,roster


def public_probes(w):
    batch,cues=inputs(w.address(),"sonda-conductual",5,480,0,8,"recolector")
    model=view(Child(genome_for("fundador"),w.birth()))
    _,_,tr=play([model]*len(batch),["recolector"]*len(batch),batch,record=True)
    return np.array(cues),np.array([v["x"] for v in tr])


def descriptor(child,cues,x):
    weights,proto,_,tags=child.member.views()
    slots=np.abs(cues[:,None]-proto).sum(-1).argmin(1)
    z=np.einsum("ntd,ndh->nth",x,weights[slots])+x[:,:,1,None]
    probs=distribution(z,COMPASS)
    routes=child.member.body.heads[0].routes
    sources=[routes[tags[i]] for i in slots]
    counts=sorted(np.unique(sources,return_counts=True)[1],reverse=True)
    other=float(counts[1]/len(cues)) if len(counts)>1 else 0.
    return probs,other


def distance(items):
    diffs=[(50*np.abs(a-b).sum(-1).mean(),100*abs(x-y)) for (a,x),(b,y) in combinations(items,2)]
    return np.mean(diffs,axis=0).tolist()


def run_genes(job):
    p,m,stamp=job
    folder=OUT/"vidas"/f"l{p:02d}"/m
    family=[roster(p,m,s) for s in range(2)]
    units=[]
    for s,rep in product(range(2),range(4)):
        w=World(VERSION+"/genes",p,0,s,rep)
        genes=family[s][0]
        units.append(Unit(w,genes,["plastico"]*len(genes),public_set(rep%2)))
    summary=run_lives(folder,units,stamp)
    last=read_group(folder/"b4.json.gz")["rows"]
    offset=0
    probes=[]
    for u in units:
        s=u.world.side
        cues,x=public_probes(u.world)
        _,index,paths=family[s]
        cache={}
        values={}
        for j,epoch in product(paths,("G0","G3")):
            items=[]
            for k in range(MUTANTS):
                loc=index[f"v/{j}/{epoch}/{k}"]
                if loc not in cache:
                    child=Child.rehydrate(last[offset+loc]["checkpoint"])
                    cache[loc]=descriptor(child,cues,x)
                items.append(cache[loc])
            values[f"{j}/{epoch}"]=distance(items)
        probes.append(dict(public_sha=digest([cues.tolist(),x.tolist()]),values=values))
        offset+=len(u.genes)
    assert offset==len(summary["rows"])
    commit(folder/"indices.json",dict(source=sha(folder/"resumen.json"),indices=[v[1] for v in family],
                                      ancestry=[v[2] for v in family],probes=probes))
    return str((folder/"indices.json").relative_to(OUT))
