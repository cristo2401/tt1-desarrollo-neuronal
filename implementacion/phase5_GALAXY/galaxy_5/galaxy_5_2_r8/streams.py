"""Only the arena knows the latent signs and context rules. Controllers get observations."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

import arena
import run_r7
from experiment import verify
from fit import cohort
from fit_r7 import restore
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, load_json, save_checkpoint
from scenes import scenes
from training import Ensemble, evaluate

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
R7 = ROOT.parent / "galaxy_5_2_r7"
BUDGETS = (1, 2, 4)
ORDERS = ((0,1,2,0,3,1,4,2,5,3,0,4), (0,2,0,1,4,1,3,5,2,3,4,5))
STEPS = 12
BLOCK = 16
REPLAY = 8
FIT_IDS = cohort("inherited")[:8]
CAL_IDS = cohort("inherited")[8:]
EVAL_IDS = cohort("fresh")


def rng(*parts):
    return np.random.default_rng(derived_seed("GALAXY_R8_BUDGET_V1", *parts))


def rule_banks():
    # Pairs of complements stay in the same split; a balanced LUT has four true entries.
    pure = {tuple((np.arange(8) >> j) % 2) for j in range(3)}
    pure |= {tuple(1-np.array(k)) for k in list(pure)}
    groups = []
    for positive in combinations(range(8),4):
        y = np.zeros(8, dtype=np.int8)
        y[list(positive)] = 1
        if not y[0] and tuple(y) not in pure:
            groups.append(y)
    order = rng("rule split").permutation(len(groups))
    banks = {}
    for key, indices in zip(("TRAIN","CAL","EVAL"), (order[:16],order[16:22],order[22:]), strict=True):
        banks[key] = np.stack([groups[i] for i in indices])
    return banks


RULES = rule_banks()


def task_plan(rid, order, split):
    r = rng("plan", rid, order)
    labels = r.permutation(6).tolist()
    selected = RULES[split][r.choice(len(RULES[split]), 4, replace=False)].copy()
    selected ^= r.integers(2, size=(4,1),dtype=np.int8)
    main, second = ("G","S") if r.integers(2) else ("S","G")
    domains = (main,second,second,"M",main,"M")
    rules = (0,1,0,2,1,3)
    return ([labels[t] for t in ORDERS[order]],
            {labels[t]:(domains[t], selected[rules[t]]) for t in range(6)},
            {labels[t]:rules[t] for t in range(6)})


def ancestry():
    for p in (R7/"artifacts/protocol.json", R7/"artifacts/complete.json", R7/"analysis/verification_seal.json"):
        verify(load_json(p)["files"])
    return run_r7.ancestry()[1]


def cache_path(rid, role):
    return ART/"sensors"/role/f"{rid}.json"


@torch.inference_mode()
def encode_group(name, group, library, selected, roles, device):
    ids, _, sets, bases = run_r7.parents(name,group,library,selected,device)
    pending = [role for role in roles if any(not cache_path(r,role).exists() for r in ids)]
    if not pending:
        return
    grid = restore(run_r7.create(bases,ids,"learned"),ids,name,group,"learned")
    for role in pending:
        records = [dict(rid=r,role=role) for r in ids]
        for domain, models in (("G",grid),("S",sets)):
            xs, ys = [], []
            for rid in ids:
                tag = "R8_"+role
                if domain=="G":
                    x,y,*_ = scenes(rid,tag,"joint",2,128)
                else:
                    x,y = arena.episodes(rid,tag,"SET",2,512)
                xs.append(x)
                ys.append(y)
            ensemble = Ensemble(models,device)
            z = evaluate(ensemble,torch.stack(xs).to(device),list(range(len(ids))))[0].cpu()
            assert torch.isfinite(z).all()
            for i,(rid,y) in enumerate(zip(ids,ys,strict=True)):
                confidence = (z[i,:,1]-z[i,:,0]).mul(.5).tanh()
                records[i][domain] = torch.stack([confidence[y==bit] for bit in (0,1)])
                records[i][domain+"_correct"] = int(((confidence>0)==y.bool()).sum())
        for rid,record in zip(ids,records,strict=True):
            path = cache_path(rid,role)
            if not path.exists():
                save_checkpoint(path,record)


def load_banks(rid,roles):
    result = {}
    for role in roles:
        record = load_checkpoint(cache_path(rid,role),device=torch.device("cpu"))
        assert record["rid"]==rid and record["role"]==role
        result[role] = {k:record[k].numpy() for k in ("G","S")}
    return result


def compose(bank, spec, n, gen):
    if n%8:
        raise ValueError("a complete balanced panel needs multiples of eight")
    domain, rule = spec
    patterns = gen.permutation(np.tile(np.arange(8),n//8))
    z = []
    for i, source in enumerate(("G","S","G") if domain=="M" else (domain,)*3):
        source_bank = bank[source]
        z.append(source_bank[(patterns >> i) & 1,gen.integers(source_bank.shape[1],size=n)])
    a,b,c = z
    features = np.column_stack((np.ones(n),a,b,c,a*b,a*c,b*c,a*b*c)).astype(np.float64)
    return features, (2*rule[patterns]-1).astype(np.float64)


@dataclass
class Encounter:
    task: int
    support: tuple
    current_x: np.ndarray
    current_y: np.ndarray
    replay_x: np.ndarray
    replay_y: np.ndarray
    replay_tags: np.ndarray
    memory: tuple


def encounters(rid,order,split,banks):
    seq, specs, _ = task_plan(rid,order,split)
    reservoir = {}
    seen = {}
    result = []
    for t,task in enumerate(seq):
        def samples(role,count):
            return compose(banks[role],specs[task],count,rng(rid,order,t,role))
        support = samples("support",16)
        x,y = samples("current",STEPS*BLOCK)
        if reservoir:
            tags = np.array([k for k,pairs in sorted(reservoir.items()) for _ in pairs],dtype=int)
            pairs = [v for _,ls in sorted(reservoir.items()) for v in ls]
            mx,my = np.stack([v[0] for v in pairs]),np.array([v[1] for v in pairs])
            idx = rng(rid,order,t,"rehearsal").integers(len(pairs),size=STEPS*REPLAY)
            rx,ry,rt = mx[idx],my[idx],tags[idx]
        else:
            mx,my,tags = np.empty((0,8)),np.empty(0),np.empty(0,dtype=int)
            rx,ry = samples("current_extra",STEPS*REPLAY)
            rt = np.full(len(ry),task)
        result.append(Encounter(task,support,x.reshape(STEPS,BLOCK,8),y.reshape(STEPS,BLOCK),
                        rx.reshape(STEPS,REPLAY,8),ry.reshape(STEPS,REPLAY),rt.reshape(STEPS,REPLAY),
                        (mx,my,tags)))
        draw = rng(rid,order,t,"reservoir")
        bucket = reservoir.setdefault(task,[])
        total = seen.get(task,0)
        for f,label in zip(x,y,strict=True):
            total += 1
            k = total-1 if total<=8 else int(draw.integers(total))
            if k<8:
                if len(bucket)<8:
                    bucket.append((f.copy(),label))
                else:
                    bucket[k]=(f.copy(),label)
        seen[task]=total
    return result


def panels(rid,order,split,bank,role,n):
    _,specs,_ = task_plan(rid,order,split)
    return {k:compose(bank,spec,n,rng(rid,order,role,k)) for k,spec in specs.items()}


def stream_hash(encounters):
    import hashlib
    digest=hashlib.sha256()
    for e in encounters:
        for v in (np.array(e.task),*e.support,e.current_x,e.current_y,e.replay_x,e.replay_y,e.replay_tags,*e.memory):
            digest.update(np.ascontiguousarray(v).tobytes())
    return digest.hexdigest()
