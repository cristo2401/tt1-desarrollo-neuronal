import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import time

import joblib
import numpy as np
import torch

from experiment import files,verify
from neurodev_galaxy2.durability import load_checkpoint,load_json,save_checkpoint,save_json,worker_lock
from organism import Organism,grade
from policy_r8 import collect_twins,fit_controllers
from stats_r8 import METHODS,summarize
from streams import (ART,ROOT,R7,BUDGETS,CAL_IDS,EVAL_IDS,FIT_IDS,ancestry,encode_group,encounters,
                     load_banks,panels,rng,stream_hash,task_plan)
from trajectory import follow,recovery_twins,score_trajectory

PUBLIC=("support","current","current_extra")
PREDICTORS=("ridge","trees")
SOURCE=("run.sh","PROTOCOL.md","streams.py","organism.py","policy_r8.py","trajectory.py",
        "stats_r8.py","campaign_r8.py","test_r8.py")
WORKERS=min(8,os.cpu_count() or 1)


def seal(path,targets):
    actual=files(sorted(set(targets)))
    if path.exists():
        if load_json(path)["files"]!=actual:
            raise ValueError(f"changed inputs for {path}")
    else:
        save_json(path,dict(files=actual),exclusive=True)


def tree(path):
    return [p for p in path.rglob("*") if p.is_file() and not p.name.startswith(".")]


def parallel(fn,ids):
    jobs=list(ids)
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=min(len(jobs),WORKERS),mp_context=mp.get_context("spawn")) as p:
        for rid in p.map(fn,jobs):
            print(fn.__name__,rid,flush=True)


def training_worker(rid):
    path=ART/"twins"/f"{rid}.json"
    if path.exists():
        load_checkpoint(path,device=torch.device("cpu"))
        return rid
    banks=load_banks(rid,(*PUBLIC,"teacher"))
    xs,ys,counts,trials=[],[],[],[]
    for order in (0,1):
        stream=encounters(rid,order,"TRAIN",banks)
        audit=panels(rid,order,"TRAIN",banks["teacher"],"teacher",256)
        for cap in BUDGETS:
            for kind in ("dynamic","fixed","noarchive"):
                x,y,n,notes=collect_twins(stream,audit,cap,kind,rng(rid,order,cap,kind,"explore"))
                xs.append(x)
                ys.append(y)
                counts.append(n)
                trials.append(dict(order=order,cap=cap,kind=kind,trace=notes))
    save_checkpoint(path,dict(id=rid,x=torch.from_numpy(np.concatenate(xs)),y=torch.from_numpy(np.concatenate(ys)),
                              counts=torch.from_numpy(np.concatenate(counts)),trials=trials))
    return rid


def fit():
    path=ART/"learners"/"controller.joblib"
    manifest=ART/"learners"/"complete.json"
    if manifest.exists():
        verify(load_json(manifest)["files"])
        return
    rows=[load_checkpoint(ART/"twins"/f"{r}.json",device=torch.device("cpu")) for r in FIT_IDS]
    assert [row["id"] for row in rows]==FIT_IDS
    x,y,n=[torch.cat([r[k] for r in rows]).numpy() for k in ("x","y","counts")]
    assert len(x)==len(y)==sum(n) and np.isfinite(x).all() and np.isfinite(y).all()
    models=fit_controllers(x,y,n)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    joblib.dump(models,tmp,compress=3)
    os.replace(tmp,path)
    notes=[s for r in rows for trial in r["trials"] for s in trial["trace"]]
    tree_model=models["trees"]
    tree_nodes=sum(len(it[0].nodes) for it in tree_model._predictors)
    save_json(path.parent/"training.json",dict(lineages=FIT_IDS,candidates=len(x),menus=len(n),
            long_updates=int(sum(len(s["utility"])*(12 if s["step"]==11 else 24) for s in notes)),
            feature_count=x.shape[1],ridge_coefficients=len(models["ridge"][-1].coef_)+1,
            tree_nodes=tree_nodes,serialized_bytes=path.stat().st_size,
            opportunity=np.mean([s["spread"] for s in notes]).item(),
            heuristic_training_regret=np.mean([s["rule_regret"] for s in notes]).item()))
    seal(manifest,[path,path.parent/"training.json",*tree(ART/"twins")])


def quick(stages,judge,origins):
    acquired,transfer=[],[]
    known=set()
    for s in stages:
        task=s["task"]
        if str(task) not in s["before"]["routes"]:
            acquired.append(grade(Organism.restore(s["post"]),judge,[task])[task])
            if origins[task] in known:
                transfer.append(grade(Organism.restore(s["ready"]),judge,[task])[task])
        known.add(origins[task])
    last=Organism.restore(stages[-1]["post"])
    retention=np.mean(list(grade(last,judge,sorted(set(last.routes)-{stages[-1]["task"]})).values()))
    return float(.50*retention+.25*np.mean(acquired)+.25*np.mean(transfer))


def cal_worker(rid):
    path=ART/"cal"/f"{rid}.json"
    if path.exists():
        load_json(path)
        return rid
    banks=load_banks(rid,(*PUBLIC,"calibration"))
    models=joblib.load(ART/"learners"/"controller.joblib")
    vals=[]
    for order in (0,1):
        st=encounters(rid,order,"CAL",banks)
        audit=panels(rid,order,"CAL",banks["calibration"],"calibration",512)
        origins=task_plan(rid,order,"CAL")[2]
        for cap in (1,2):
            for kind in ("dynamic","fixed"):
                for p in (*PREDICTORS,"rule"):
                    _,steps=follow(st,cap,kind,p,models)
                    vals.append(dict(order=order,cap=cap,kind=kind,policy=p,score=quick(steps,audit,origins)))
    save_json(path,dict(rows=vals))
    return rid


def pick():
    path=ART/"selection.json"
    if path.exists():
        return
    vals=[v for r in CAL_IDS for v in load_json(ART/"cal"/f"{r}.json")["rows"]]
    scores={k:{p:float(np.mean([v["score"] for v in vals if (v["kind"],v["policy"])==(k,p)]))
               for p in (*PREDICTORS,"rule")} for k in ("dynamic","fixed")}
    dyn=max(PREDICTORS,key=scores["dynamic"].get)
    fix=max(PREDICTORS,key=scores["fixed"].get)
    primary=max(("rule",fix),key=scores["fixed"].get)
    other=fix if primary=="rule" else "rule"
    save_json(path,dict(dynamic=dyn,fixed=primary,fixed_other=other,scores=scores,
                        cal=CAL_IDS,train=FIT_IDS,evaluation=EVAL_IDS),exclusive=True)


def policies(sel):
    return dict(dynamic=("dynamic",sel["dynamic"],None), fixed=("fixed",sel["fixed"],None),
                dynamic_rule=("dynamic","rule",None),fixed_other=("fixed",sel["fixed_other"],None),
                no_archive=("noarchive",sel["dynamic"],None),shared=("shared","rule",None),
                dynamic_four=("dynamic",sel["dynamic"],4),fixed_four=("fixed",sel["fixed"],4))


def external_worker(rid):
    sel=load_json(ART/"selection.json")
    methods=policies(sel)
    assert set(METHODS)==set(methods)
    models=joblib.load(ART/"learners"/"controller.joblib")
    banks=load_banks(rid,(*PUBLIC,"repair_fit"))
    for order in (0,1):
        stream=encounters(rid,order,"EVAL",banks)
        fingerprint=stream_hash(stream)
        _,specs,_=task_plan(rid,order,"EVAL")
        for cap in BUDGETS:
            path=ART/"external_traces"/f"{rid}_{order}_{cap}.json"
            if path.exists():
                assert load_json(path)["stream"]==fingerprint
                continue
            arms={}
            for name,(kind,policy,quota) in methods.items():
                m,steps=follow(stream,cap,kind,policy,models,quota=quota)
                rec=recovery_twins(m,stream,rid,order,specs,banks["repair_fit"])
                assert stream_hash(stream)==fingerprint
                arms[name]=dict(stages=steps,recovery=rec,policy=policy)
            save_json(path,dict(rid=rid,order=order,cap=cap,stream=fingerprint,arms=arms),exclusive=True)
    return rid


def score_worker(rid):
    roles=("outside","damage_check","repair_score")
    banks=load_banks(rid,roles)
    for order in (0,1):
        data=[panels(rid,order,"EVAL",banks[r],r,512) for r in roles]
        _,specs,origins=task_plan(rid,order,"EVAL")
        for cap in BUDGETS:
            name=f"{rid}_{order}_{cap}.json"
            path=ART/"scores"/name
            if path.exists():
                load_json(path)
                continue
            trace=load_json(ART/"external_traces"/name)
            arms={k:score_trajectory(tr,*data,specs,origins) for k,tr in trace["arms"].items()}
            save_json(path,dict(rid=rid,order=order,cap=cap,arms=arms,n=512,stream=trace["stream"]),exclusive=True)
    return rid


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    with worker_lock(ART/".lock"):
        lib,sel=ancestry()
        seal(ART/"protocol.json",[ROOT/s for s in SOURCE]+[R7/"artifacts/complete.json",R7/"analysis/verification_seal.json"])
        done=ART/"complete.json"
        if done.exists():
            verify(load_json(done)["files"])
            print("R8 verificada",flush=True)
            return
        if not (ART/"environment.json").exists():
            import sklearn
            save_json(ART/"environment.json",dict(device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,workers=WORKERS))
        assert load_json(ART/"environment.json")["device"]==device
        for g in range(6):
            extra="teacher" if g<4 else "calibration"
            encode_group("inherited",g,lib,sel,(*PUBLIC,extra),device)
        parallel(training_worker,FIT_IDS)
        fit()
        parallel(cal_worker,CAL_IDS)
        pick()
        seal(ART/"controller_seal.json",[ART/"protocol.json",ART/"selection.json",*tree(ART/"cal"),
                *tree(ART/"learners"),*tree(ART/"twins"),*tree(ART/"sensors"/"teacher"),*tree(ART/"sensors"/"calibration")])
        for g in range(6):
            encode_group("fresh",g,lib,sel,(*PUBLIC,"repair_fit"),device)
        parallel(external_worker,EVAL_IDS)
        seal(ART/"decisions_seal.json",[ART/"controller_seal.json",*tree(ART/"external_traces"),
            *(p for r in (*PUBLIC,"repair_fit") for p in tree(ART/"sensors"/r))])
        for g in range(6):
            encode_group("fresh",g,lib,sel,("outside","damage_check","repair_score"),device)
        parallel(score_worker,EVAL_IDS)
        summarize()
        allfiles=tree(ART)
        seal(done,allfiles)
        ancestry()
        verify(load_json(done)["files"])
        print("R8 completada y verificada",flush=True)


if __name__=="__main__":
    run()
