"""Fresh raw panels and paired lifelong streams for the stopping experiment."""
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

import run_r7
from arena_r9 import make
from arena_r10 import Visit, draw_pool, raw_scenes
from fit_r7 import restore
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, save_checkpoint
from streams import BLOCK, REPLAY, STEPS, Encounter, RULES
from training import Ensemble, evaluate

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
R10 = ROOT.parent / "galaxy_5_2_r10"
REGIMES = ("main","replica","biased","near","two_six")
CAPACITIES = (1,2)
LABEL_COST = .0015
LEVELS = (8,12,16)


def rng(*parts):
    return np.random.default_rng(derived_seed("GALAXY.5.2-R11.v1", *parts))


def cohort(regime):
    return "B" if regime=="replica" else "A"


def roles(groups, suffixes):
    return [g+"_"+s for g in groups for s in suffixes]


def design(rid, order, split, regime, rep=0):
    if regime not in REGIMES or split!="EVAL" and regime in ("near","two_six"):
        raise ValueError((split,regime))
    gen = rng("schedule",rid,order,split,cohort(regime),rep)
    tags = gen.permutation(6).tolist()
    sequence = gen.permutation(np.repeat(np.arange(6),2)).tolist()
    # Random interleaving conditioned on the first encounter with an alias following its original.
    for base,alias in ((0,2),(1,4)):
        if sequence.index(base)>sequence.index(alias):
            sequence = [alias if t==base else base if t==alias else t for t in sequence]
    domain = ("S","G") if gen.integers(2) else ("G","S")
    a,b = domain
    table = RULES[split]
    if regime=="two_six":
        table = np.zeros((28,8),dtype=np.int8)
        for i,ix in enumerate(combinations(range(8),2)):
            table[i,list(ix)] = 1
    chosen = table[gen.choice(len(table),4,replace=False)].copy()
    chosen ^= gen.integers(2,size=(4,1),dtype=np.int8)
    if regime=="near":
        for j in (0,1):
            for bit in gen.permutation(8):
                v = chosen[j].copy()
                v[bit] ^= 1
                if j==0 or not np.array_equal(v,chosen[2]):
                    chosen[j+2] = v
                    break
    identities = (0,1,0,2,1,3)
    tasks = {k:(family,chosen[u]) for k,family,u in zip(tags,(a,b,b,"M",a,"M"),identities,strict=True)}
    return [tags[i] for i in sequence],tasks,dict(zip(tags,identities))


def files_for(subroles, ids):
    return [p for role in subroles for rid in ids for p in (ART/"sensors"/role).glob(rid+".*")]


def banks_for(rid, subroles):
    result = {}
    for role in subroles:
        rec = load_checkpoint(ART/"sensors"/role/(rid+".json"),device=torch.device("cpu"))
        if (rec["rid"],rec["role"])!=(rid,role):
            raise ValueError("sensor identity mismatch")
        result[role] = {k:rec[k].numpy() for k in ("G","S")}
    return result


def fresh_scenes(rid,role):
    return raw_scenes(rid,"R11_"+role)


@torch.inference_mode()
def encode(group,origin,library,selection,subroles,device):
    ids,_,sets,base = run_r7.parents(origin,group,library,selection,device)
    paths = lambda role: [ART/"sensors"/role/(rid+".json") for rid in ids]
    pending = [role for role in subroles if any(not p.exists() for p in paths(role))]
    if not pending:
        return
    grid = restore(run_r7.create(base,ids,"learned"),ids,origin,group,"learned")
    for role in pending:
        samples = [fresh_scenes(rid,role) for rid in ids]
        result = [dict(rid=rid,role=role) for rid in ids]
        for family,models in (("G",grid),("S",sets)):
            x = torch.stack([s[family][0] for s in samples]).to(device)
            scores = evaluate(Ensemble(models,device),x,list(range(len(ids))))[0].cpu()
            for i,s in enumerate(samples):
                y = s[family][1]
                z = ((scores[i,:,1]-scores[i,:,0])*.5).tanh()
                assert torch.isfinite(z).all()
                result[i][family] = torch.stack([z[y==k] for k in (0,1)])
        for p,rec in zip(paths(role),result,strict=True):
            if not p.exists():
                save_checkpoint(p,rec)


def environment(rid, order, split, regime, banks, rep=0):
    g = cohort(regime)
    sequence,tasks,_ = design(rid,order,split,regime,rep)
    buffers,counts,events = {},{},[]
    for t,task in enumerate(sequence):
        def random_stream(role):
            return rng("experience",rid,order,split,g,rep,t,role)
        def samples(role,n):
            return make(banks[g+"_"+role],tasks[task],n,random_stream(role))
        family,rule = tasks[task]
        pool,cells = draw_pool(banks[g+"_pool"],family,random_stream("pool"),
                               "skew" if regime=="biased" else "uniform")
        x,y = samples("current",STEPS*BLOCK)
        stored = [(tag,a,b) for tag,rows in sorted(buffers.items()) for a,b in rows]
        if stored:
            tags = np.array([v[0] for v in stored])
            mx,my = np.stack([v[1] for v in stored]),np.array([v[2] for v in stored])
            ix = random_stream("replay").integers(len(my),size=STEPS*REPLAY)
            rx,ry,rt = mx[ix],my[ix],tags[ix]
        else:
            mx,my,tags = np.empty((0,8)),np.empty(0),np.empty(0,dtype=int)
            rx,ry = samples("extra",STEPS*REPLAY)
            rt = np.full(len(ry),task)
        e = Encounter(task,(np.empty((0,8)),np.empty(0)),x.reshape(STEPS,BLOCK,8),y.reshape(STEPS,BLOCK),
                      rx.reshape(STEPS,REPLAY,8),ry.reshape(STEPS,REPLAY),rt.reshape(STEPS,REPLAY),(mx,my,tags))
        events.append(Visit(e,pool,(2*rule[cells]-1).astype(float)))
        bucket = buffers.setdefault(task,[])
        n = counts.get(task,0)
        gen = random_stream("reservoir")
        for row,label in zip(x,y,strict=True):
            n += 1
            i = n-1 if n<=8 else int(gen.integers(n))
            if i<8:
                if n<=8:
                    bucket.append((row.copy(),label))
                else:
                    bucket[i] = (row.copy(),label)
        counts[task] = n
    return events


def outside(rid, order, split, regime, banks, role, n=512, rep=0):
    g = cohort(regime)
    tasks = design(rid,order,split,regime,rep)[1]
    return {task:make(banks[g+"_"+role],s,n,rng("panel",rid,order,split,g,rep,task,role)) for task,s in tasks.items()}
