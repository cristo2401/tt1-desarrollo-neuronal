"""Generate causal labels, match the mining control and fit the complete two-by-two design."""
from collections import defaultdict
from functools import lru_cache
import os
import platform

import joblib
import numpy as np
import torch

from arena_r13 import (ART,CAPS,FIT_IDS,PUBLIC,R12,ROOT,banks_for,encode,flags,generator,judge,
                       schedule,sensor_files,sensor_roles)
from campaign_r8 import seal, tree
from development import menu
from experiment import verify
from fork_r13 import CLASSES, OUTCOMES, judge_actions, other_future, prefix_step, reference_path
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from organism import Organism
from policy_r12 import DevelopmentController, fit_one
from policy_r13 import CELLS, KINDS, infer, siblings
from train_r12 import WORKERS, configure, parallel

BASE_REPS, RESERVE_REPS, CHECK_REPS = 8,18,2
TOTAL_REPS = BASE_REPS+RESERVE_REPS+CHECK_REPS
SOURCE = ("PROTOCOL.md","run.sh","arena_r13.py","fork_r13.py","policy_r13.py","train_r13.py")
CLEAR = .01


@lru_cache(maxsize=1)
def mentor():
    return DevelopmentController.load()


@lru_cache(maxsize=2)
def teacher_bank(rid):
    return banks_for(rid,sensor_roles("A",(*PUBLIC,"teacher","witness")))


def collect(job):
    rid,rep = job
    path = ART/"teacher"/f"{rid}_{rep}.json"
    if path.exists():
        load_checkpoint(path,device=torch.device("cpu"))
        return
    hist = mentor()
    acq,bank = hist.acquisition,teacher_bank(rid)
    panel = ("main","close","balanced","skew")[rep%4] if rep<BASE_REPS+RESERVE_REPS else "main"
    xs,ys,meta,types,parents = [],[],[],[],[]
    for order in (0,1):
        sched = schedule(rid,order,"TRAIN",panel,rep,bank)
        gates = flags(sched.sequence,sched.identities)
        judges = [judge(rid,order,"TRAIN",panel,rep,bank,k,256) for k in ("teacher","witness")]
        for cap in CAPS:
            paid,refs = reference_path(acq,sched.events,cap)
            m = Organism(cap,"dynamic")
            prefix = np.zeros((2,5))
            random = generator("behavior",rid,rep,order,cap)
            for t,v in enumerate(sched.events):
                e = v.stream
                fr = menu(acq,m,t,e.task,e.memory,paid[t].presented(v.pool_x))
                second = other_future(acq,sched,t,bank,paid,refs,cap)
                twins = judge_actions(acq,m,fr,t,[(sched.events,paid),second],judges,prefix,sched.identities)
                xs.append(fr.features)
                ys.append(twins)
                types.extend(CLASSES.index(p.kind) for p in fr.plans)
                parents.extend(siblings(fr.plans).tolist())
                meta.append([order,cap,t,len(fr.plans),fr.legacy])
                coin = random.random()
                if coin<.35:
                    idx = fr.legacy
                elif coin<.60:
                    idx = hist.choose(fr,"long")
                elif coin<.75:
                    idx = fr.guarded
                elif coin<.85:
                    idx = fr.strict
                else:
                    kind = random.choice(sorted({p.kind for p in fr.plans}))
                    idx = int(random.choice([i for i,p in enumerate(fr.plans) if p.kind==kind]))
                prefix += prefix_step(m,fr.plans[idx],t,e,gates[t],judges)
    save_checkpoint(path,dict(reader=rid,rep=rep,x=torch.from_numpy(np.concatenate(xs).astype(np.float32)),
                         y=torch.from_numpy(np.concatenate(ys)),states=torch.tensor(meta),
                         kinds=torch.tensor(types),sibling=torch.tensor(parents)))


def read_teacher():
    xs,ys,types,sib,meta = [],[],[],[],[]
    for i,rid in enumerate(FIT_IDS):
        for rep in range(TOTAL_REPS):
            z = load_checkpoint(ART/"teacher"/f"{rid}_{rep}.json",device=torch.device("cpu"))
            if (z["reader"],z["rep"])!=(rid,rep):
                raise ValueError("teacher checkpoint identity")
            states = z["states"].numpy()
            assert len(states)==48 and states[:,3].sum()==len(z["x"])
            meta.append(np.column_stack((np.full(48,i),np.full(48,rep),states)))
            for col,batch in (("x",xs),("y",ys),("kinds",types),("sibling",sib)):
                batch.append(z[col].numpy())
    return tuple(np.concatenate(a) for a in (xs,ys,types,sib,meta))


def matched_states(meta,gaps):
    """Use only the screening future of reserve states. Counts and legal menus are exactly matched."""
    reader,rep,order,cap,t,size,anchor = meta.T
    base = rep<BASE_REPS
    reserve = (rep>=BASE_REPS)&(rep<BASE_REPS+RESERVE_REPS)
    strata = defaultdict(list)
    for i in np.flatnonzero(reserve):
        strata[(int(reader[i]),int(cap[i]),int(t[i]),int(size[i]))].append(i)
    natural,enriched = base.copy(),base.copy()
    for key,indices in sorted(strata.items()):
        queue = generator("paired sampling",*key).permutation(indices).tolist()
        n = (len(queue)+2)//3
        positives = [i for i in queue if gaps[i]>=CLEAR][:(n+1)//2]
        top = set(positives)
        complement = [i for i in queue if i not in top]
        natural[queue[:n]] = True
        enriched[positives+complement[:n-len(positives)]] = True
        assert sum(natural[indices])==sum(enriched[indices])==n
    return natural,enriched


def protection_gaps(raw,kinds,starts,sizes):
    gaps = np.full((len(starts),2),-np.inf)
    for i,(start,n) in enumerate(zip(starts,sizes,strict=True)):
        v = raw[start:start+n,:,1]
        p = kinds[start:start+n]==1
        if p.any():
            gaps[i] = v[p].max(0)-v[~p].max(0)
    return gaps


def weighted_rms(x,w):
    return float(np.sqrt(np.average(np.square(x),weights=w)))


def fit(device):
    x,raw,kinds,sibling,meta = read_teacher()
    sizes,anchors = meta[:,5],meta[:,6]
    starts = np.r_[0,np.cumsum(sizes[:-1])]
    owners = np.repeat(np.arange(len(sizes)),sizes)
    sibling = starts[owners]+sibling
    base = meta[:,1]<BASE_REPS
    hold = meta[:,1]>=BASE_REPS+RESERVE_REPS
    gaps = protection_gaps(raw,kinds,starts,sizes)
    natural,enriched = matched_states(meta,gaps[:,0])
    assert np.array_equal(sizes[natural].sum(),sizes[enriched].sum()) and not np.any((natural|enriched)&hold)
    # Supplement screening and fitting use different conditional futures and different judges.
    targets = raw[:,1,:2].copy()
    targets[base[owners]] = raw[base[owners],:,:2].mean(axis=1)
    direct = targets-targets[(starts+anchors)[owners]]
    paired = targets-targets[sibling]
    row_weight = 1./sizes[owners]
    pcounts = np.add.reduceat((kinds==1).astype(int),starts)
    pair_weight = 1./np.maximum(1,pcounts[owners])
    models,diagnostics = {},{}
    for cell in CELLS:
        target = int(cell.startswith("j_"))
        states = enriched if cell.endswith("_enriched") else natural
        models[cell],diagnostics[cell] = {},{}
        for kind in KINDS:
            group,stats = {},{}
            for head,y,w,valid in (("direct",direct[:,target],row_weight,np.ones(len(x),dtype=bool)),
                                   ("pair",paired[:,target],pair_weight,kinds==1)):
                training = states[owners]&valid
                internal = hold[owners]&valid
                scale = max(.0001,weighted_rms(y[base[owners]&valid],w[base[owners]&valid]))/.10
                fitted = fit_one(kind,x[training],y[training]/scale,w[training],device,17 if head=="direct" else 23)
                group[head] = dict(fit=fitted,scale=scale)
                pred = infer(group[head],x[internal])
                stats[head] = dict(rmse=weighted_rms(pred-y[internal],w[internal]),zero=weighted_rms(y[internal],w[internal]),scale=scale)
            models[cell][kind],diagnostics[cell][kind] = group,stats
    out = ART/"models"
    out.mkdir(exist_ok=True,parents=True)
    tmp = out/"heads.tmp"
    joblib.dump(models,tmp,compress=3)
    os.replace(tmp,out/"heads.joblib")
    selection_rows = [[int(r),int(p),int(o),int(c),int(t),bool(n),bool(e)] for (r,p,o,c,t,_,_),n,e in
                      zip(meta,natural,enriched,strict=True) if n or e]
    save_json(out/"sample.json",dict(columns=["train_reader","rep","order","capacity","visit","natural","enriched"],rows=selection_rows))
    def counts(mask):
        return dict(states=int(mask.sum()),alternatives=int(sizes[mask].sum()),screen_positive=int((gaps[mask,0]>=CLEAR).sum()),
                    witness_positive=int((gaps[mask,1]>=CLEAR).sum()),both_positive=int((gaps[mask]>=CLEAR).all(1).sum()))
    save_json(out/"training.json",dict(states=len(meta),action_futures=int(raw.shape[0]*2),base=counts(base),internal=counts(hold),
              reserve=counts(~base&~hold),natural_supplement=counts(natural&~base),enriched_supplement=counts(enriched&~base),
              common_supplement=counts(natural&enriched&~base),natural_fit=counts(natural),enriched_fit=counts(enriched),
              features=x.shape[1],outcomes=OUTCOMES,diagnostics=diagnostics))


def run():
    device = configure()
    with worker_lock(ART/".train.lock"):
        past = [R12/"artifacts"/"complete.json",R12/"analysis"/"verification_seal.json",R12/"analysis"/"extension_verification_seal.json"]
        for f in past:
            verify(load_json(f)["files"])
        protocol = ART/"protocol.json"
        seal(protocol,[*(ROOT/f for f in SOURCE),*past])
        end = ART/"fit_seal.json"
        if end.exists():
            verify(load_json(end)["files"])
            return
        machine = ART/"environment.json"
        if not machine.exists():
            save_json(machine,dict(device=device,gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                     torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),workers=WORKERS))
        if load_json(machine)["device"]!=device:
            raise ValueError("device changed on resume")
        roles = sensor_roles("A",(*PUBLIC,"teacher","witness"))
        encode(FIT_IDS,roles,device)
        print("TRAIN: sensores preparados.",flush=True)
        parallel(collect,[(r,p) for p in range(TOTAL_REPS) for r in FIT_IDS])
        print("TRAIN: futuros contrafactuales completos.",flush=True)
        fit(device)
        seal(end,[protocol,machine,*tree(ART/"models"),*tree(ART/"teacher"),*sensor_files(FIT_IDS,roles)])
        print("TRAIN: cuatro combinaciones de objetivo y muestra selladas.",flush=True)


if __name__=="__main__":
    run()
