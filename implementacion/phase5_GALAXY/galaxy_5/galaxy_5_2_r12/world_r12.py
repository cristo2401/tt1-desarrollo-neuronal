"""Prospective raw observations, split-disjoint rules and paired lifelong encounters."""
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

import run_r7
from arena_r9 import make
from arena_r10 import Visit, draw_pool, raw_scenes
from fit_r7 import restore
from live_r8 import Readers
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, save_checkpoint
from streams import BLOCK, CAL_IDS, EVAL_IDS, Encounter, FIT_IDS, REPLAY, RULES, STEPS, ancestry

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
R11 = ROOT.parent / "galaxy_5_2_r11"
CAPS = (1, 2)
PANELS = ("main", "replica", "close", "balanced", "skew")
PUBLIC = ("pool", "current", "extra")


def rng(*parts):
    return np.random.default_rng(derived_seed("GALAXY.5.2-R12.v1", *parts))


def sensor_file(rid, role):
    return ART / "sensors" / role / (rid + ".json")


def series(panel):
    return "B" if panel == "replica" else "A"


def sensor_roles(groups, names):
    return [g+"_"+name for g in groups for name in names]


def banks_for(rid, names):
    result = {}
    for role in names:
        record = load_checkpoint(sensor_file(rid, role), device=torch.device("cpu"))
        if (record["reader"], record["role"]) != (rid, role):
            raise ValueError("wrong sensory bank")
        result[role] = {k:record[k].numpy() for k in ("G","S")}
    return result


def raw(rid, role):
    return raw_scenes(rid, "R12_"+role)


@torch.inference_mode()
def encode(ids, roles, device):
    origin = "fresh" if ids == EVAL_IDS else "inherited"
    groups = range(6) if origin == "fresh" else (range(4) if ids == FIT_IDS else range(4,6))
    library, selected = ancestry()
    for group in groups:
        keys, _, sets, base = run_r7.parents(origin, group, library, selected, device)
        missing = {rid:[role for role in roles if not sensor_file(rid,role).exists()] for rid in keys}
        if not any(missing.values()):
            continue
        grid = restore(run_r7.create(base, keys, "learned"), keys, origin, group, "learned")
        for rid, g, s in zip(keys,grid,sets,strict=True):
            reader = Readers(g,s).eval().to(device)
            for role in missing[rid]:
                values = dict(reader=rid, role=role)
                for family,(x,y) in raw(rid,role).items():
                    z = reader(family,x.to(device)).cpu()
                    if not torch.isfinite(z).all():
                        raise ValueError("invalid sensory output")
                    values[family] = torch.stack([z[y==bit] for bit in (0,1)])
                save_checkpoint(sensor_file(rid,role),values)


def neighbor_tables():
    patterns = np.zeros((56,8), dtype=np.int8)
    for i, positions in enumerate(combinations(range(8),3)):
        patterns[i,list(positions)] = 1
    order = rng("neighbor split").permutation(len(patterns))
    return {s:np.concatenate((patterns[ix],1-patterns[ix])) for s,ix in
            zip(("TRAIN","CAL","EVAL"),(order[:28],order[28:40],order[40:]),strict=True)}


NEIGHBORS = neighbor_tables()


def design(rid, order, split, panel, rep=0):
    if panel not in PANELS or order not in (0,1):
        raise ValueError("unsupported trajectory")
    g = rng("design", rid, order, split, series(panel), rep)
    tags = g.permutation(6).tolist()
    sequence = g.permutation(np.repeat(np.arange(6),2)).tolist()
    for base, alias in ((0,2),(1,4)):
        if sequence.index(base) > sequence.index(alias):
            sequence = [alias if t==base else base if t==alias else t for t in sequence]
    bank = RULES[split]
    chosen = bank[g.choice(len(bank),4,replace=False)].copy()
    chosen ^= g.integers(2,size=(4,1),dtype=np.int8)
    count = {"balanced":0,"close":2}.get(panel,1)
    for j in range(count):
        adjacent = NEIGHBORS[split][np.count_nonzero(NEIGHBORS[split]!=chosen[j],axis=1)==1]
        if j:
            adjacent = adjacent[np.any(adjacent!=chosen[2],axis=1)]
        if not len(adjacent):
            # The split has no one-bit neighbor for this orientation. Pick a distinct base that has one.
            for k in g.permutation(len(bank)):
                candidate = bank[k]
                if any(np.array_equal(candidate,v) or np.array_equal(1-candidate,v) for h,v in enumerate(chosen) if h!=j):
                    continue
                allowed = NEIGHBORS[split][np.count_nonzero(NEIGHBORS[split]!=candidate,axis=1)==1]
                if j:
                    allowed = allowed[np.any(allowed!=chosen[2],axis=1)]
                if len(allowed):
                    adjacent,chosen[j] = allowed,candidate
                    break
        if not len(adjacent):
            raise ValueError("no distinct neighbor in this split")
        chosen[2+j] = adjacent[g.integers(len(adjacent))]
    assert len({tuple(r) for r in chosen})==4
    first,second = ("G","S") if g.integers(2) else ("S","G")
    origins = (0,1,0,2,1,3)
    tasks = {tag:(family,chosen[raw_id]) for tag,family,raw_id in zip(tags,(first,second,second,"M",first,"M"),origins,strict=True)}
    return [tags[i] for i in sequence], tasks, dict(zip(tags,origins))


def stream(banks, group, sequence, tasks, key, *, skew=False, initial=None):
    buffers = {} if initial is None else {tag:list(rows) for tag,rows in initial.items()}
    counts = {tag:len(rows) for tag,rows in buffers.items()}
    visits = []
    for t,tag in enumerate(sequence):
        def sample(role,n):
            return make(banks[group+"_"+role], tasks[tag], n, rng(*key,t,role))
        family,rule = tasks[tag]
        pool,cells = draw_pool(banks[group+"_pool"],family,rng(*key,t,"pool"),"skew" if skew else "uniform")
        x,y = sample("current",STEPS*BLOCK)
        past = [(k,a,b) for k,rows in sorted(buffers.items()) for a,b in rows]
        if past:
            tags = np.array([k for k,_,_ in past])
            mx,my = np.stack([a for _,a,_ in past]),np.asarray([b for _,_,b in past])
            ix = rng(*key,t,"replay").integers(len(tags),size=STEPS*REPLAY)
            rx,ry,rt = mx[ix],my[ix],tags[ix]
        else:
            mx,my,tags = np.empty((0,8)),np.empty(0),np.empty(0,dtype=int)
            rx,ry = sample("extra",STEPS*REPLAY)
            rt = np.full(len(ry),tag)
        episode = Encounter(tag,(np.empty((0,8)),np.empty(0)),x.reshape(STEPS,BLOCK,8),y.reshape(STEPS,BLOCK),
                            rx.reshape(STEPS,REPLAY,8),ry.reshape(STEPS,REPLAY),rt.reshape(STEPS,REPLAY),(mx,my,tags))
        visits.append(Visit(episode,pool,(2*rule[cells]-1).astype(float)))
        reservoir = rng(*key,t,"reservoir")
        bucket = buffers.setdefault(tag,[])
        n = counts.get(tag,0)
        for a,b in zip(x,y,strict=True):
            n += 1
            i = n-1 if n<=8 else int(reservoir.integers(n))
            if i<8:
                if n<=8:
                    bucket.append((a.copy(),b))
                else:
                    bucket[i] = (a.copy(),b)
        counts[tag] = n
    return visits


def world(rid,order,split,panel,banks,rep=0):
    sequence,tasks,identities = design(rid,order,split,panel,rep)
    group = series(panel)
    key = ("experience",rid,order,split,group,rep)
    return stream(banks,group,sequence,tasks,key,skew=panel=="skew"),identities


def judge_for(rid,order,split,panel,banks,role,rep=0,size=512):
    _,tasks,_ = design(rid,order,split,panel,rep)
    group = series(panel)
    return {tag:make(banks[group+"_"+role],spec,size,rng("judge",rid,order,split,group,rep,role,tag))
            for tag,spec in tasks.items()}
