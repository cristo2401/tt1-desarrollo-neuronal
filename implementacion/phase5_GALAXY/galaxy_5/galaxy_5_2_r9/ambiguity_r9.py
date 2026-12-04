"""A separate, matched two-branch retrieval assay at a known information boundary."""
import numpy as np
import torch
from collections import defaultdict

import campaign_r8 as old
from arena_r9 import ART,ROOT,EVAL_IDS,RULES,banks_for,features,rng
from metric_r9 import LOSSES,branch_views,describe,load_encoders,similarities
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from organism import Action,Organism,accuracy
from policy_r8 import quality
from stats_r8 import ci
from streams import ancestry
from arena_r9 import encode

OUT=ROOT/"analysis"/"ambiguity"


def draw(bank,n,gen,tag,mode):
    if mode=="iid":
        pattern=gen.integers(8,size=n)
    elif mode=="biased":
        p=np.full(8,.3/8)
        p[gen.choice(8,2,replace=False)]+=.7/2
        pattern=gen.choice(8,size=n,p=p)
    else:
        pattern=gen.permutation(np.tile(np.arange(8),n//8))
    cols=[]
    for j,k in enumerate(("G","S","G") if tag=="M" else (tag,)*3):
        raw=bank[k]
        cols.append(raw[(pattern>>j)&1,gen.integers(raw.shape[1],size=n)])
    return features(*cols),pattern


def worker(rid):
    path=OUT/f"{rid}.json"
    if path.exists():
        load_json(path)
        return rid
    enc=load_encoders()
    banks=banks_for(rid,("amb_fit","amb_check","amb_support"))
    tables=np.concatenate((RULES["EVAL"],1-RULES["EVAL"]))
    rows=[]
    for distance in (1,4):
        for rep in range(32):
            gen=rng("amb",rid,distance,rep)
            a=tables[gen.integers(len(tables))]
            if distance==1:
                b=a.copy()
                b[gen.integers(8)]^=1
            else:
                near=tables[np.sum(tables!=a,axis=1)==distance]
                b=near[gen.integers(len(near))]
            rules=(b,a) if rep%2 else (a,b)
            models=[]
            competence=[]
            views=[]
            for j,rule in enumerate(rules):
                m=Organism(1,"dynamic")
                m.apply(Action("grow",0),0,0)
                for _ in range(12):
                    xx,bits=draw(banks["amb_fit"],24,gen,("G","S")[j],"balanced")
                    yy=(2*rule[bits]-1).astype(float)
                    m.update(0,xx[:16],yy[:16],xx[16:],yy[16:],np.zeros(8,dtype=int))
                xx,pat=draw(banks["amb_check"],256,gen,"M","balanced")
                competence.append(accuracy(m.predict(0,xx),2*rule[pat]-1))
                views.append(branch_views(m,0))
                models.append(m)
            for regime in ("iid","biased"):
                xx,pattern=draw(banks["amb_support"],16,gen,"M",regime)
                yy=[(2*r[pattern]-1).astype(float) for r in rules]
                observed=not np.array_equal(*yy)
                descriptors=np.stack([describe(xx,y) for y in yy])
                pr=np.broadcast_to(np.stack(views),(2,2,3,16))
                record={}
                for method in ("direct","raw",*LOSSES):
                    if method=="direct":
                        outputs=[m.predict(0,xx) for m in models]
                        ix=[max(range(2),key=lambda j:(accuracy(outputs[j],y),quality(outputs[j],y))) for y in yy]
                    else:
                        ix=similarities(descriptors,pr,method,enc).argmax(1)
                    assert observed or ix[0]==ix[1]
                    record[method]=[bool(ix[0]==0),bool(ix[1]==1)]
                rows.append(dict(distance=distance,rep=rep,regime=regime,observed=observed,accuracy=competence,methods=record))
    save_json(path,dict(rows=rows))
    return rid


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with worker_lock(OUT/".lock"):
        old.verify(load_json(ART/"complete.json")["files"])
        old.seal(OUT/"protocol.json",[ROOT/"AMBIGUITY.md",ROOT/"ambiguity_r9.py",ART/"complete.json"])
        if (OUT/"complete.json").exists():
            old.verify(load_json(OUT/"complete.json")["files"])
            return
        lib,sel=ancestry()
        for g in range(6):
            encode(g,"fresh",lib,sel,("amb_fit","amb_check","amb_support"),"cuda" if torch.cuda.is_available() else "cpu")
        old.parallel(worker,EVAL_IDS)
        result={}
        for distance in (1,4):
            for regime in ("iid","biased"):
                rows=[[r for r in load_json(OUT/f"{rid}.json")["rows"] if r["distance"]==distance and r["regime"]==regime] for rid in EVAL_IDS]
                cells={}
                for k in ("all","visible","hidden"):
                    sub=[[r for r in rr if k=="all" or r["observed"]==(k=="visible")] for rr in rows]
                    sub=[s for s in sub if s]
                    if not sub:
                        continue
                    cells[k]={name:ci([np.mean([all(r["methods"][name]) for r in s]) for s in sub]) for name in ("direct","raw",*LOSSES)}
                    cells[k]["pairs"]=sum(map(len,sub))
                result[f"{distance}_{regime}"]=dict(cells=cells,competent=sum(min(r["accuracy"])>=.90 for s in rows for r in s))
        save_json(OUT/"summary.json",result)
        old.seal(OUT/"complete.json",old.tree(OUT)+[p for role in ("amb_fit","amb_check","amb_support") for p in old.tree(ART/"sensors"/role)])
        print("Pares de reglas verificados.")


if __name__=="__main__":
    main()
