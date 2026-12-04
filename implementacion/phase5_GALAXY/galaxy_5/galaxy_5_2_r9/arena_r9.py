from itertools import combinations
from pathlib import Path
import numpy as np
import torch

import arena
import run_r7
from fit_r7 import restore
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, save_checkpoint
from scenes import scenes
from streams import Encounter, BLOCK, REPLAY, STEPS, RULES, FIT_IDS, CAL_IDS, EVAL_IDS
from training import Ensemble, evaluate

ROOT=Path(__file__).resolve().parent
ART=ROOT/"artifacts"
R8=ROOT.parent/"galaxy_5_2_r8"
CAPS=(1,2)
REGIMES=("iid","new_rules","biased")
PUBLIC=("support","current","extra")
ORDERS=((0,1,3,2,0,4,3,1,5,2,4,5),(1,0,4,3,1,2,5,0,4,3,5,2))


def rng(*parts):
    return np.random.default_rng(derived_seed("GALAXY_R9_METRIC_V1",*parts))


def unbalanced():
    rows=[]
    for ix in combinations(range(8),3):
        a=np.zeros(8,dtype=np.int8)
        a[list(ix)]=1
        rows.append(a)
    return np.stack(rows)


def plan(rid,order,split,rep,regime):
    if split!="EVAL" and regime!="iid":
        raise ValueError("stress panels are external")
    gen=rng("schedule",rid,order,rep)
    ids=gen.permutation(6).tolist()
    a,b=("G","S") if gen.integers(2) else ("S","G")
    domains=(a,b,b,"M",a,"M")
    origins=(0,1,0,2,1,3)
    bank=unbalanced() if regime=="new_rules" else RULES[split]
    tables=bank[gen.choice(len(bank),size=4,replace=False)].copy()
    tables^=gen.integers(2,size=(4,1),dtype=np.int8)
    return [ids[t] for t in ORDERS[order]],{ids[t]:(domains[t],tables[origins[t]]) for t in range(6)},dict(zip(ids,origins))


def features(a,b,c):
    return np.stack((np.ones_like(a),a,b,c,a*b,a*c,b*c,a*b*c),axis=-1).astype(np.float64)


def make(bank,spec,n,gen,mode="balanced",fav=None):
    domain,rule=spec
    if mode=="balanced":
        assert n%8==0
        p=gen.permutation(np.tile(np.arange(8),n//8))
    elif mode=="biased":
        prob=np.full(8,.30/8)
        prob[fav]+=.70/2
        p=gen.choice(8,size=n,p=prob)
    else:
        assert mode=="iid"
        p=gen.integers(8,size=n)
    values=[]
    for j,k in enumerate(("G","S","G") if domain=="M" else (domain,)*3):
        v=bank[k]
        values.append(v[(p>>j)&1,gen.integers(v.shape[1],size=n)])
    return features(*values),(2*rule[p]-1).astype(np.float64)


def panels(rid,order,split,rep,regime,bank,role,n):
    _,specs,_=plan(rid,order,split,rep,regime)
    return {k:make(bank,s,n,rng(rid,order,rep,role,k)) for k,s in specs.items()}


def encounters(rid,order,split,rep,regime,banks):
    seq,specs,_=plan(rid,order,split,rep,regime)
    buckets,seen={},{}
    visits=[]
    for t,task in enumerate(seq):
        def sample(role,n,mode="balanced"):
            fav=rng(rid,order,rep,t,"skew").choice(8,2,replace=False)
            return make(banks[role],specs[task],n,rng(rid,order,rep,t,role),mode,fav)
        support=sample("support",16,"biased" if regime=="biased" else "iid")
        x,y=sample("current",STEPS*BLOCK)
        previous=[(tag,f,v) for tag,rows in sorted(buckets.items()) for f,v in rows]
        if previous:
            tags=np.array([r[0] for r in previous])
            mx=np.stack([r[1] for r in previous])
            my=np.array([r[2] for r in previous])
            idx=rng(rid,order,rep,t,"replay").integers(len(my),size=STEPS*REPLAY)
            rx,ry,rt=mx[idx],my[idx],tags[idx]
        else:
            mx,my,tags=np.empty((0,8)),np.empty(0),np.empty(0,dtype=int)
            rx,ry=sample("extra",STEPS*REPLAY)
            rt=np.full(len(ry),task)
        visits.append(Encounter(task,support,x.reshape(STEPS,BLOCK,8),y.reshape(STEPS,BLOCK),
            rx.reshape(STEPS,REPLAY,8),ry.reshape(STEPS,REPLAY),rt.reshape(STEPS,REPLAY),(mx,my,tags)))
        bucket=buckets.setdefault(task,[])
        total=seen.get(task,0)
        gen=rng(rid,order,rep,t,"reservoir")
        for f,v in zip(x,y,strict=True):
            total+=1
            i=total-1 if total<=8 else int(gen.integers(total))
            if i<8:
                if len(bucket)<8:
                    bucket.append((f.copy(),v))
                else:
                    bucket[i]=(f.copy(),v)
        seen[task]=total
    return visits


def cache(rid,role):
    return ART/"sensors"/role/f"{rid}.json"


def banks_for(rid,roles):
    out={}
    for role in roles:
        record=load_checkpoint(cache(rid,role),device=torch.device("cpu"))
        assert record["id"]==rid and record["role"]==role
        out[role]={k:record[k].numpy() for k in ("G","S")}
    return out


@torch.inference_mode()
def encode(group,name,lib,sel,roles,device):
    ids,_,sets,base=run_r7.parents(name,group,lib,sel,device)
    todo=[r for r in roles if any(not cache(rid,r).exists() for rid in ids)]
    if not todo:
        return
    grid=restore(run_r7.create(base,ids,"learned"),ids,name,group,"learned")
    for role in todo:
        records=[dict(id=rid,role=role) for rid in ids]
        for layout,models in (("G",grid),("S",sets)):
            xx,yy=[],[]
            for rid in ids:
                key="R9_"+role
                x,y=(scenes(rid,key,"joint",2,128)[:2] if layout=="G" else arena.episodes(rid,key,"SET",2,512))
                xx.append(x); yy.append(y)
            z=evaluate(Ensemble(models,device),torch.stack(xx).to(device),list(range(len(ids))))[0].cpu()
            assert torch.isfinite(z).all()
            for i,y in enumerate(yy):
                val=((z[i,:,1]-z[i,:,0])*.5).tanh()
                records[i][layout]=torch.stack([val[y==bit] for bit in (0,1)])
        for rid,rec in zip(ids,records,strict=True):
            if not cache(rid,role).exists():
                save_checkpoint(cache(rid,role),rec)
