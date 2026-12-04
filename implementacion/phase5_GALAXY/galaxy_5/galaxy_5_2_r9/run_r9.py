from dataclasses import asdict
import os
import sys
import joblib
import numpy as np
import sklearn
import torch

import campaign_r8 as old
from arena_r9 import (ART,ROOT,R8,CAPS,REGIMES,PUBLIC,FIT_IDS,CAL_IDS,EVAL_IDS,encode,encounters,
                      banks_for,plan,panels,rng)
from controller import collect,fit_values,METHODS,MARGINS,THRESHOLDS
from experiment import verify
from metric_r9 import LOSSES,load_encoders,train_metrics
from neurodev_galaxy2.durability import load_checkpoint,load_json,save_checkpoint,save_json,worker_lock
from rollout_r9 import follow,grade_record,objective
from stats_r9 import summarize
from streams import ancestry,stream_hash

SOURCE=("run.sh","PROTOCOL.md","arena_r9.py","controller.py","metric_r9.py","rollout_r9.py","stats_r9.py","run_r9.py","test_r9.py")
SIMPLE=("direct","arrival","raw","delayed","r8_menu")
CHOICES=(*SIMPLE,*LOSSES)


def prior_model():
    return joblib.load(R8/"artifacts/learners/controller.joblib")["trees"]


def worker_twins(rid):
    path=ART/"twins"/f"{rid}.json"
    if path.exists():
        load_checkpoint(path,device=torch.device("cpu"))
        return rid
    banks=banks_for(rid,(*PUBLIC,"witness"))
    prior=prior_model()
    donations=[]
    for rep in range(4):
        for o in range(2):
            stream=encounters(rid,o,"TRAIN",rep,"iid",banks)
            witness=panels(rid,o,"TRAIN",rep,"iid",banks["witness"],"witness",256)
            for k in CAPS:
                for kind in ("dynamic","fixed"):
                    donations.append(collect(stream,witness,k,kind,prior,rng(rid,o,rep,k,kind,"explore")))
    row={k:torch.from_numpy(np.concatenate([v[k] for v in donations])) for k in donations[0]}
    save_checkpoint(path,dict(id=rid,arrays=row))
    return rid


def fit():
    models_path=ART/"models"/"values.joblib"
    done=ART/"fit_seal.json"
    if done.exists():
        verify(load_json(done)["files"])
        return
    encoders=load_encoders()
    rows=[]
    for rid in FIT_IDS:
        ck=load_checkpoint(ART/"twins"/f"{rid}.json",device=torch.device("cpu"))
        assert ck["id"]==rid
        rows.append({k:v.numpy() for k,v in ck["arrays"].items()})
    models=fit_values(rows,encoders)
    models_path.parent.mkdir(exist_ok=True,parents=True)
    temp=models_path.with_suffix(".tmp")
    joblib.dump(models,temp,compress=3)
    os.replace(temp,models_path)
    size=np.concatenate([r["n"] for r in rows])
    save_json(ART/"models"/"training.json",dict(menus=len(size),options=int(size.sum()),updates=int(12*size.sum()),
        tree_nodes={k:sum(len(branch[0].nodes) for branch in m._predictors) for k,m in models.items()}))
    old.seal(done,[ART/"protocol.json",*old.tree(ART/"meta"),*old.tree(ART/"twins"),*old.tree(ART/"models"),
         *(p for role in ("metric_queries","metric_fit","metric_check","witness") for p in old.tree(ART/"sensors"/role)),
         *(p for role in PUBLIC for rid in FIT_IDS for p in (ART/"sensors"/role).glob(rid+".*"))])


def components():
    return prior_model(),joblib.load(ART/"models"/"values.joblib"),load_encoders()


def worker_cal(rid):
    path=ART/"cal"/f"{rid}.json"
    if path.exists():
        load_json(path)
        return rid
    pieces=components()
    banks=banks_for(rid,(*PUBLIC,"calibration"))
    vals=[]
    for rep in range(2):
        for o in range(2):
            st=encounters(rid,o,"CAL",rep,"iid",banks)
            outer=panels(rid,o,"CAL",rep,"iid",banks["calibration"],"calibration",512)
            origins=plan(rid,o,"CAL",rep,"iid")[2]
            for k in CAPS:
                for kind in ("dynamic","fixed"):
                    for method in CHOICES:
                        thresholds=THRESHOLDS if method=="direct" else (0.,) if method=="r8_menu" else MARGINS
                        for h in thresholds:
                            tr=follow(st,k,kind,method,h,*pieces)
                            metrics=grade_record(tr,outer,origins)["metrics"]
                            vals.append(dict(rep=rep,order=o,cap=k,kind=kind,method=method,h=h,score=objective(metrics)))
    save_json(path,dict(rows=vals))
    return rid


def select():
    rows=[s for rid in CAL_IDS for s in load_json(ART/"cal"/f"{rid}.json")["rows"]]
    settings={}
    for kind in ("dynamic","fixed"):
        choices={}
        for method in CHOICES:
            sub=[s for s in rows if s["kind"]==kind and s["method"]==method]
            vals={h:float(np.mean([s["score"] for s in sub if s["h"]==h])) for h in sorted({s["h"] for s in sub})}
            h=max(vals,key=vals.get)
            choices[method]=dict(h=h,score=vals[h],grid={str(u):v for u,v in vals.items()})
        settings[kind]=choices
    def best(kind,names):
        return max(names,key=lambda name:settings[kind][name]["score"])
    out=dict(settings=settings,metric=best("dynamic",LOSSES),simple=best("dynamic",SIMPLE),
             fixed=best("fixed",CHOICES),training=FIT_IDS,calibration=CAL_IDS,evaluation=EVAL_IDS)
    path=ART/"choice.json"
    if path.exists():
        assert load_json(path)==out
    else:
        save_json(path,out,exclusive=True)


def arms(choice):
    methods={k:("dynamic",k,choice["settings"]["dynamic"][k]["h"]) for k in CHOICES}
    methods["r8_four"]=("dynamic","r8_four",0.)
    for label,k in (("fixed_best",choice["fixed"]),("fixed_matched",choice["metric"])):
        methods[label]=("fixed",k,choice["settings"]["fixed"][k]["h"])
    return methods


def tag(rid,regime,o,k):
    return f"{rid}_{regime}_{o}_{k}.json"


def worker_external(rid):
    choice=load_json(ART/"choice.json")
    parts=components()
    banks=banks_for(rid,PUBLIC)
    for regime in REGIMES:
        for o in range(2):
            st=encounters(rid,o,"EVAL",0,regime,banks)
            fingerprint=stream_hash(st)
            for k in CAPS:
                path=ART/"decisions"/tag(rid,regime,o,k)
                if path.exists():
                    assert load_json(path)["stream"]==fingerprint
                    continue
                tracks={}
                for label,(kind,method,h) in arms(choice).items():
                    placebo=(rid,regime,o,k) if label in (choice["metric"],choice["simple"]) else None
                    tracks[label]=follow(st,k,kind,method,h,*parts,placebo=placebo)
                    assert stream_hash(st)==fingerprint
                save_json(path,dict(id=rid,regime=regime,order=o,cap=k,stream=fingerprint,arms=tracks),exclusive=True)
    return rid


def worker_score(rid):
    banks=banks_for(rid,("outside","advisor"))
    for regime in REGIMES:
        for o in range(2):
            origins=plan(rid,o,"EVAL",0,regime)[2]
            outside=panels(rid,o,"EVAL",0,regime,banks["outside"],"outside",512)
            advisor=panels(rid,o,"EVAL",0,regime,banks["advisor"],"advisor",256)
            for k in CAPS:
                name=tag(rid,regime,o,k)
                path=ART/"scores"/name
                if path.exists():
                    load_json(path)
                    continue
                record=load_json(ART/"decisions"/name)
                data={label:grade_record(track,outside,origins,advisor) for label,track in record["arms"].items()}
                save_json(path,dict(id=rid,regime=regime,cap=k,order=o,stream=record["stream"],arms=data),exclusive=True)
    return rid


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    with worker_lock(ART/".lock"):
        ancestor_files=[R8/"artifacts"/s for s in ("complete.json","protocol.json","controller_seal.json","selection.json")]
        for p in ancestor_files[:-1]:
            verify(load_json(p)["files"])
        lib,sel=ancestry()
        old.seal(ART/"protocol.json",[ROOT/s for s in SOURCE]+ancestor_files)
        done=ART/"complete.json"
        if done.exists():
            verify(load_json(done)["files"])
            print("Entrega R9 verificada.",flush=True)
            return
        if not (ART/"environment.json").exists():
            save_json(ART/"environment.json",dict(device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                     torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__))
        assert load_json(ART/"environment.json")["device"]==device
        control=ART/"controller_seal.json"
        if not control.exists():
            if not (ART/"fit_seal.json").exists():
                for g in range(4):
                    encode(g,"inherited",lib,sel,(*PUBLIC,"metric_queries","metric_fit","metric_check","witness"),device)
                train_metrics(device)
                old.parallel(worker_twins,FIT_IDS)
                fit()
            verify(load_json(ART/"fit_seal.json")["files"])
            for g in (4,5):
                encode(g,"inherited",lib,sel,(*PUBLIC,"calibration"),device)
            old.parallel(worker_cal,CAL_IDS)
            select()
            old.seal(control,[ART/"fit_seal.json",ART/"choice.json",*old.tree(ART/"cal"),
                *old.tree(ART/"sensors"/"calibration"),
                *(p for role in PUBLIC for rid in CAL_IDS for p in (ART/"sensors"/role).glob(rid+".*"))])
        verify(load_json(control)["files"])
        frozen=ART/"decisions_seal.json"
        if not frozen.exists():
            for g in range(6):
                encode(g,"fresh",lib,sel,PUBLIC,device)
            old.parallel(worker_external,EVAL_IDS)
            old.seal(frozen,[control,*old.tree(ART/"decisions"),*(p for role in PUBLIC for p in old.tree(ART/"sensors"/role))])
        verify(load_json(frozen)["files"])
        for g in range(6):
            encode(g,"fresh",lib,sel,("outside","advisor"),device)
        old.parallel(worker_score,EVAL_IDS)
        summarize()
        old.seal(done,old.tree(ART))
        verify(load_json(done)["files"])
        print("R9 completada y verificada.",flush=True)


if __name__=="__main__":
    run()
