"""Collect every legal action from the same state and fit short- and long-horizon advantages."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing as mp
import os
import platform

import numpy as np
import torch

from campaign_r8 import seal, tree
from development import advance, commit, common_support, menu
from experiment import verify
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from organism import Organism
from organism_r10 import ActiveDevelopmentController
from policy_r12 import KINDS, LABELS, fit_one, save_models, values
from twins_r12 import OUTCOMES, fork
from world_r12 import ART, CAPS, FIT_IDS, PUBLIC, R11, ROOT, banks_for, encode, judge_for, rng, sensor_roles, world

FIT_REPS, CHECK_REPS = 10, 2
WORKERS = min(12,len(os.sched_getaffinity(0)))
CORE_FILES = ("PROTOCOL.md","run.sh","world_r12.py","development.py","twins_r12.py","policy_r12.py","train_r12.py")


def parallel(fn,jobs):
    with ProcessPoolExecutor(max_workers=min(len(jobs),WORKERS),mp_context=mp.get_context("spawn")) as pool:
        for _ in pool.map(fn,jobs,chunksize=1):
            pass


@lru_cache(maxsize=1)
def reference():
    return ActiveDevelopmentController.load()


@lru_cache(maxsize=2)
def training_banks(rid):
    return banks_for(rid,sensor_roles("A",(*PUBLIC,"teacher")))


def teacher(job):
    rid,rep = job
    path = ART/"teacher"/f"{rid}_{rep}.json"
    if path.exists():
        load_checkpoint(path,device=torch.device("cpu"))
        return
    banks,acq = training_banks(rid),reference()
    regime = ("main","close","balanced","skew")[rep%4]
    xs,ys,sizes,kinds,anchors = [],[],[],[],[]
    for order in (0,1):
        env,_ = world(rid,order,"TRAIN",regime,banks,rep)
        panel = judge_for(rid,order,"TRAIN",regime,banks,"teacher",rep,256)
        for cap in CAPS:
            paid = common_support(acq,env,cap)
            model = Organism(cap,"dynamic")
            gen = rng("teacher path",rid,rep,order,cap)
            for t,v in enumerate(env):
                e = v.stream
                frame = menu(acq,model,t,e.task,e.memory,paid[t].presented(v.pool_x))
                outcomes = np.stack([fork(acq,model,p,t,env,paid,panel) for p in frame.plans])
                xs.append(frame.features)
                ys.append(outcomes)
                sizes.append(len(frame.plans))
                kinds.extend([("reuse","adapt","grow").index(p.kind) for p in frame.plans])
                anchors.append(frame.legacy)
                coin = gen.random()
                if coin<.4:
                    ix = frame.legacy
                elif coin<.60:
                    ix = frame.strict
                elif coin<.78:
                    ix = frame.guarded
                else:
                    category = gen.choice(sorted({p.kind for p in frame.plans}))
                    ix = int(gen.choice([i for i,p in enumerate(frame.plans) if p.kind==category]))
                guard = commit(model,frame.plans[ix],e.task,t,e.memory)
                advance(model,e,guard)
                model.check()
    save_checkpoint(path,dict(reader=rid,rep=rep,x=torch.tensor(np.concatenate(xs),dtype=torch.float32),
                              y=torch.tensor(np.concatenate(ys)),sizes=torch.tensor(sizes),kinds=torch.tensor(kinds),
                              anchors=torch.tensor(anchors)))


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return "cuda" if torch.cuda.is_available() else "cpu"


def fit(device):
    x,y,weights,check,groups,categories = [],[],[],[],[],[]
    for rid in FIT_IDS:
        for rep in range(FIT_REPS+CHECK_REPS):
            z = load_checkpoint(ART/"teacher"/f"{rid}_{rep}.json",device=torch.device("cpu"))
            assert (z["reader"],z["rep"])==(rid,rep)
            sizes = z["sizes"].numpy()
            offsets = np.r_[0,np.cumsum(sizes[:-1])]
            raw = z["y"].numpy()
            target = raw[:,-2:]-np.repeat(raw[offsets+z["anchors"].numpy(),-2:],sizes,axis=0)
            x.append(z["x"].numpy())
            y.append(target)
            weights.extend(np.repeat(1/sizes,sizes))
            check.extend([rep>=FIT_REPS]*len(raw))
            groups.extend(sizes.tolist())
            categories.extend(z["kinds"].tolist())
    x,y,w = np.concatenate(x),np.concatenate(y),np.asarray(weights)
    check = np.array(check,dtype=bool)
    models, diagnostics = {},{}
    for j,target in enumerate(LABELS):
        heads,internal = {},{}
        for i,kind in enumerate(KINDS):
            head = fit_one(kind,x[~check],y[~check,j],w[~check],device,77*j+i)
            estimate = values(head,x[check])
            internal[kind] = dict(rmse=float(np.average((estimate-y[check,j])**2,weights=w[check])**.5),
                zero_rmse=float(np.average(y[check,j]**2,weights=w[check])**.5))
            heads[kind] = head
        models[target],diagnostics[target] = heads,internal
    save_models(models)
    save_json(ART/"models"/"training.json",dict(train_states=len(FIT_IDS)*FIT_REPS*48,holdout_states=len(FIT_IDS)*CHECK_REPS*48,
         training_twins=int((~check).sum()),holdout_twins=int(check.sum()),outcomes=OUTCOMES,
         twins_by_kind=np.bincount(categories,minlength=3).tolist(),features=x.shape[1],diagnostics=diagnostics,
         training_lineages=FIT_IDS))


def run():
    device = configure()
    with worker_lock(ART/".fit.lock"):
        predecessors = [R11/"artifacts"/"complete.json",R11/"analysis"/"verification_seal.json",R11/"analysis"/"novelty_seal.json"]
        for path in predecessors:
            verify(load_json(path)["files"])
        protocol = ART/"protocol.json"
        seal(protocol,[*(ROOT/f for f in CORE_FILES),*predecessors])
        end = ART/"fit_seal.json"
        if end.exists():
            verify(load_json(end)["files"])
            return
        machine = ART/"environment.json"
        if not machine.exists():
            save_json(machine,dict(device=device,gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                                   python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,workers=WORKERS))
        if load_json(machine)["device"]!=device:
            raise ValueError("device changed on resume")
        roles = sensor_roles("A",(*PUBLIC,"teacher"))
        encode(FIT_IDS,roles,device)
        print("TRAIN: lectores preparados.",flush=True)
        parallel(teacher,[(rid,rep) for rid in FIT_IDS for rep in range(FIT_REPS+CHECK_REPS)])
        print("TRAIN: gemelos completados.",flush=True)
        fit(device)
        seal(end,[protocol,machine,*tree(ART/"models"),*tree(ART/"teacher"),*(p for r in roles for rid in FIT_IDS for p in (ART/"sensors"/r).glob(rid+".*"))])
        print("TRAIN: políticas selladas.",flush=True)


if __name__=="__main__":
    run()
