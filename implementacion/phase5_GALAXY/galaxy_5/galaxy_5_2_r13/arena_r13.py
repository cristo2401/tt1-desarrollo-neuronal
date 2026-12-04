"""Fresh R13 sensors and conditional futures for the unchanged twelve-visit R12 arena."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import run_r7
from arena_r10 import raw_scenes
from fit_r7 import restore
from live_r8 import Readers
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, save_checkpoint
from world_r12 import (CAL_IDS, CAPS, EVAL_IDS, FIT_IDS, PANELS, PUBLIC, ancestry, design,
                        judge_for, sensor_roles, series, stream, world)

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
R12 = ROOT.parent / "galaxy_5_2_r12"
OFFSET = 130_000
MAIN_PANELS = ("main","replica")
J_WEIGHTS = np.array([.30,.35,.20,.15,-.015])


def generator(*parts):
    return np.random.default_rng(derived_seed("GALAXY.5.2-R13.v1",*parts))


def raw(rid,role):
    return raw_scenes(rid,"R13_"+role)


def bank_dir(role):
    return ART/"sensors"/role


def sensor_files(ids,roles):
    return [p for role in roles for rid in ids for p in bank_dir(role).glob(rid+".*")]


def banks_for(rid,roles):
    values = {}
    for role in roles:
        record = load_checkpoint(bank_dir(role)/(rid+".json"),device=torch.device("cpu"))
        if (record["reader"],record["role"])!=(rid,role):
            raise ValueError("sensory identity mismatch")
        values[role] = {f:record[f].numpy() for f in ("G","S")}
    return values


@torch.inference_mode()
def encode(ids,roles,device):
    if ids not in (FIT_IDS,CAL_IDS,EVAL_IDS):
        raise ValueError("unknown reader cohort")
    origin = "fresh" if ids==EVAL_IDS else "inherited"
    groups = range(6) if ids==EVAL_IDS else range(4) if ids==FIT_IDS else range(4,6)
    library,selected = ancestry()
    for k in groups:
        keys,_,sets,base = run_r7.parents(origin,k,library,selected,device)
        missing = {rid:[r for r in roles if not (bank_dir(r)/(rid+".json")).exists()] for rid in keys}
        if not any(missing.values()):
            continue
        grid = restore(run_r7.create(base,keys,"learned"),keys,origin,k,"learned")
        for rid,g,s in zip(keys,grid,sets,strict=True):
            reader = Readers(g,s).eval().to(device)
            for role in missing[rid]:
                record = dict(reader=rid,role=role)
                for family,(x,y) in raw(rid,role).items():
                    z = reader(family,x.to(device)).cpu()
                    if not torch.isfinite(z).all():
                        raise ValueError("invalid sensor readings")
                    record[family] = torch.stack([z[y==b] for b in (0,1)])
                save_checkpoint(bank_dir(role)/(rid+".json"),record)


@dataclass
class Schedule:
    sequence: list
    tasks: dict
    identities: dict
    events: list
    group: str
    skew: bool
    key: tuple


def schedule(rid,order,split,panel,rep,banks):
    seed = OFFSET+rep
    events,ids = world(rid,order,split,panel,banks,seed)
    seq,tasks,_ = design(rid,order,split,panel,seed)
    return Schedule(seq,tasks,ids,events,series(panel),panel=="skew",(rid,order,split,panel,rep))


def judge(rid,order,split,panel,rep,banks,role,size):
    return judge_for(rid,order,split,panel,banks,role,rep=OFFSET+rep,size=size)


def flags(seq,identities):
    seen,rules = set(),set()
    gates = []
    for tag in seq:
        first = tag not in seen
        alias = first and identities[tag] in rules
        gates.append((first,alias))
        seen.add(tag)
        rules.add(identities[tag])
    if len(seq)!=12 or sum(a for a,_ in gates)!=6 or sum(b for _,b in gates)!=2:
        raise ValueError("terminal metric requires six first visits and two transfers")
    return gates


def update_reservoir(rows,count,event,random):
    """Update a copied per-task arena reservoir using the full lifetime sample count."""
    for x,y in zip(event.current_x.reshape(-1,8),event.current_y.ravel(),strict=True):
        count += 1
        i = count-1 if count<=8 else int(random.integers(count))
        if i<8:
            pair = (x.copy(),y)
            if len(rows)<8:
                rows.append(pair)
            else:
                rows[i] = pair
    return count


def alternative(s,t,banks):
    """The entire prefix, including this encounter, is identical across the two futures."""
    if not 0<=t<len(s.events):
        raise ValueError("unknown landmark")
    if t==len(s.events)-1:
        return s.events
    prefix = s.sequence[:t+1]
    remaining = s.sequence[t+1:]
    random = generator(*s.key,t,"conditional order")
    # Preserve the hidden original/alias direction of each transferred rule, including when neither has appeared.
    original = list(dict.fromkeys(s.sequence))
    pairs = [(a,b) for j,a in enumerate(original) for b in original[j+1:] if s.identities[a]==s.identities[b]]
    for _ in range(1000):
        suffix = random.permutation(remaining).tolist()
        seq = prefix+suffix
        if all(seq.index(a)<seq.index(b) for a,b in pairs):
            break
    else:
        raise RuntimeError("could not draw a conditional order")
    mx,my,mt = s.events[t+1].stream.memory
    buffers = {k:list(zip(mx[mt==k],my[mt==k],strict=True)) for k in sorted(set(prefix))}
    counts = {k:sum(s.events[i].stream.current_y.size for i,tag in enumerate(prefix) if tag==k) for k in buffers}
    result = list(s.events[:t+1])
    for j,tag in enumerate(suffix,t+1):
        key = ("R13 conditional",*s.key,t,j)
        v, = stream(banks,s.group,[tag],s.tasks,key,skew=s.skew,initial=buffers)
        result.append(v)
        rows = buffers.setdefault(tag,[])
        counts[tag] = update_reservoir(rows,counts.get(tag,0),v.stream,generator(*key,"reservoir"))
    return result
