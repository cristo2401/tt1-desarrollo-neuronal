"""Bounded comparison of R13's paired decision with a veto calibrated on its independent internal set."""
from collections import Counter
from functools import lru_cache
import os
import json
from hashlib import file_digest

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from arena_r13 import (CAPS,EVAL_IDS,PUBLIC,ancestry,flags,judge,raw,schedule,sensor_roles,series)
from campaign_r8 import seal,tree
from common53 import ART,PROJECT,ROOT,R13,check,ratio
from development import menu,Plan
from fork_r13 import reference_path,other_future,judge_actions,prefix_step
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_checkpoint,load_json,save_checkpoint,save_json,worker_lock
from organism import Organism
from policy_r13 import PRIMARY,TerminalController,infer
from train_r12 import configure,parallel
from train_r13 import BASE_REPS,RESERVE_REPS,read_teacher
from run_r10 import fingerprint

OUT=ART/"risk"
OFFSET=530000


class Risk:
    def __init__(self,model,threshold,native):
        self.model,self.threshold,self.native=model,threshold,native

    def decide(self,features,protect,anchor,siblings,valid=None):
        # Score every row in the same two heads and risk model. Mask padding after prediction.
        heads=self.native.models[PRIMARY]["trees"]
        base=infer(heads["direct"],features)
        base[anchor]=0.
        pair=infer(heads["pair"],features)
        scores=np.where(protect,base[siblings]+pair,base)
        if valid is not None:
            scores=np.where(valid,scores,-np.inf)
        margin=heads["direct"]["scale"]*.10*self.native.choice["ratio"]
        best=int(scores.argmax())
        if scores[best]<=margin:
            best=anchor
        ordinary=np.where(protect,-np.inf,scores)
        other=int(ordinary.argmax()) if ordinary.max()>margin else anchor
        risk=np.clip(self.model.predict(features),0.,1.)
        return best,other if protect[best] and risk[best]>self.threshold else best,risk

    def choose(self,frame):
        from policy_r13 import siblings
        mask=np.array([p.protect for p in frame.plans])
        best,safe,_=self.decide(frame.features,mask,frame.legacy,siblings(frame.plans))
        assert best==self.native.choose(frame,"other_form")
        return best,safe


@lru_cache(maxsize=1)
def policy():
    # The public export includes the fitted hierarchy and its calibration.
    # A full research checkout with the upstream fit uses its original loader.
    snapshot = ART / "controlador_5_3.joblib"
    if snapshot.is_file() and not (R13 / "artifacts" / "fit_seal.json").exists():
        with (ART / "controlador_5_3.procedencia.json").open(encoding="utf-8") as record:
            hashes = json.load(record)["fuentes_sha256"]
        for path in (OUT / "risk.joblib", OUT / "calibration.json",
                     R13 / "artifacts/models/heads.joblib", R13 / "artifacts/selection.json"):
            with path.open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != hashes[path.relative_to(PROJECT).as_posix()]:
                    raise ValueError(f"Published controller differs from fitted input: {path.name}")
        with snapshot.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != "8c35ef7f216f79544efadf0d88c71aa849e74069fe1f59931679d92e8b6d33df":
                raise ValueError("GALAXY.5.3 controller snapshot integrity failure")
            stream.seek(0)
            return joblib.load(stream)
    return Risk(joblib.load(OUT/"risk.joblib"),load_json(OUT/"calibration.json")["threshold"],TerminalController.load())


def fit():
    dest=OUT/"fit.json"
    if dest.exists():
        check(dest)
        return
    x,y,kinds,sibling,meta=read_teacher()
    sizes=meta[:,5]; starts=np.r_[0,sizes.cumsum()[:-1]]
    protected=kinds==1
    target=np.zeros(len(x)); weights=np.zeros(len(x))
    internal=meta[:,1]>=BASE_REPS+RESERVE_REPS
    for ix,n in zip(starts,sizes,strict=True):
        block=slice(ix,ix+n); mask=protected[block]; scores=y[block,:,1]
        if mask.any():
            best=scores[~mask].max(0)
            target[block]=np.mean(scores<=best-.01,axis=1)
            weights[block]=mask/mask.sum()
    training=protected & ~np.repeat(internal,sizes)
    model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=12,min_samples_leaf=30,
                learning_rate=.055,l2_regularization=4.,early_stopping=False,random_state=53001)
    model.fit(x[training],target[training],sample_weight=weights[training]/weights[training].mean())
    native=TerminalController.load()
    proto=Risk(model,1.,native)
    grid=np.linspace(0,1,21)
    hits=np.zeros(len(grid),int); false=hits.copy(); eligible=0
    for i in np.flatnonzero(internal):
        ix,n=starts[i],sizes[i]; sl=slice(ix,ix+n); mask=protected[sl]
        if not mask.any():
            continue
        best,_,risk=proto.decide(x[sl],mask,meta[i,-1],sibling[sl])
        scores=y[sl,:,1]; gap=scores[mask].max(0)-scores[~mask].max(0)
        eligible+=1
        if mask[best]:
            accepted=risk[best]<=grid
            hits+=accepted*np.all(gap>=.01)
            false+=accepted*np.all(gap<=-.01)
    chosen=max((i for i in range(len(grid)) if hits[i]>=.9*hits[-1]),key=lambda i:(-false[i],i)) if hits[-1] else len(grid)-1
    temp=OUT/"risk.tmp"
    joblib.dump(model,temp,compress=3);os.replace(temp,OUT/"risk.joblib")
    save_json(OUT/"calibration.json",dict(threshold=float(grid[chosen]),internal_states=int(internal.sum()),eligible=eligible,
              training_actions=int(training.sum()),grid=grid.tolist(),hits=hits.tolist(),false=false.tolist()))
    seal(dest,[OUT/"design.json",OUT/"calibration.json",OUT/"risk.joblib"])


@torch.inference_mode()
def encode(roles,device):
    origin=ancestry()
    for g in range(6):
        ids,readers=readers_group(g,*origin,device)
        for rid,reader in zip(ids,readers,strict=True):
            for role in roles:
                p=OUT/"sensors"/role/(rid+".json")
                if p.exists():
                    continue
                bank={}
                for family,(x,y) in raw(rid,"G53_"+role).items():
                    z=reader(family,x.to(device)).cpu()
                    bank[family]=torch.stack([z[y==b] for b in (0,1)])
                save_checkpoint(p,dict(reader=rid,role=role,**bank))


@lru_cache(maxsize=3)
def banks(rid,roles):
    bank={}
    for role in roles:
        rec=load_checkpoint(OUT/"sensors"/role/(rid+".json"),device=torch.device("cpu"))
        assert (rid,role)==(rec["reader"],rec["role"])
        bank[role]={k:rec[k].numpy() for k in ("G","S")}
    return bank


def unit(job,measure):
    rid,panel,rep=job
    pol=policy(); acq=pol.native.acquisition
    roles=(*PUBLIC,"judge","witness") if measure else PUBLIC
    bank=banks(rid,tuple(sensor_roles(series(panel),roles)))
    filename=f"{rid}_{panel}_{rep}.json"
    target=OUT/("scores" if measure else "decisions")/filename
    if target.exists():
        load_json(target)
        return
    if measure:
        frozen=load_json(OUT/"decisions"/filename)["rows"]
    rows=[]
    for order in (0,1):
        s=schedule(rid,order,"EVAL",panel,OFFSET+rep,bank)
        if measure:
            judges=[judge(rid,order,"EVAL",panel,OFFSET+rep,bank,k,512) for k in ("judge","witness")]
        gates=flags(s.sequence,s.identities)
        for cap in CAPS:
            paid,refs=reference_path(acq,s.events,cap)
            m=Organism(cap,"dynamic"); prefix=np.zeros((2,5))
            method="r11" if (rep+order+cap)%2==0 else "r12"
            for t,v in enumerate(s.events):
                e=v.stream; fr=menu(acq,m,t,e.task,e.memory,paid[t].presented(v.pool_x))
                base,safe=pol.choose(fr)
                choice=pol.native.choose(fr,method)
                row=dict(o=order,c=cap,t=t,plans=[p.pack() for p in fr.plans],base=base,safe=safe,parent=choice,
                         indices=paid[t].indices,labels=paid[t].labels)
                if measure:
                    assert row==frozen[len(rows)]
                    alt=other_future(acq,s,t,bank,paid,refs,cap)
                    ys=judge_actions(acq,m,fr,t,[(s.events,paid),alt],judges,prefix,s.identities)
                    row["j"]=ys[:,:,1].tolist()
                    prefix+=prefix_step(m,fr.plans[choice],t,e,gates[t],judges)
                else:
                    from development import commit,advance
                    guard=commit(m,fr.plans[choice],e.task,t,e.memory);advance(m,e,guard)
                rows.append(row)
    save_json(target,dict(reader=rid,panel=panel,rep=rep,rows=rows))


def decide(job):
    unit(job,False)


def evaluate(job):
    unit(job,True)


def summarize():
    panels={}
    for panel in ("main","replica"):
        readers=[]
        for rid in EVAL_IDS:
            ct=Counter()
            for rep in (0,1):
                for row in load_json(OUT/"scores"/f"{rid}_{panel}_{rep}.json")["rows"]:
                    vals=np.array(row["j"]); mask=np.array([p["protect"] for p in row["plans"]])
                    ct.update(states=1,action_futures=vals.size)
                    if not mask.any(): continue
                    gap=vals[mask].max(0)-vals[~mask].max(0)
                    pos,neg=bool(min(gap)>=.01),bool(max(gap)<=-.01)
                    ct.update(positive=int(pos),negative=int(neg))
                    for a in ("base","safe"):
                        ct[a+"_hits"]+=int(pos and mask[row[a]])
                        ct[a+"_false"]+=int(neg and mask[row[a]])
            readers.append(ct)
        def v(k): return np.array([r[k] for r in readers])
        ds=ratio(v("safe_hits")-v("base_hits"),v("positive"))
        df=ratio(v("safe_false")-v("base_false"),v("negative"))
        gate=bool(sum(v("positive"))>=24 and np.count_nonzero(v("positive"))>=8 and v("base_hits").sum()>0
                 and v("safe_hits").sum()>=.9*v("base_hits").sum() and ds["ci"][0]>=-.05 and df["ci"] and df["ci"][1]<0)
        panels[panel]=dict(counts=dict(sum(readers,Counter())),lineages_positive=int(np.count_nonzero(v("positive"))),
                           delta_recall=ds,delta_false=df,gate=gate,lineages=[dict(r) for r in readers])
    save_json(OUT/"summary.json",dict(panels=panels,confirmed=all(p["gate"] for p in panels.values())))


def run():
    with worker_lock(OUT/".run.lock"):
        device=configure()
        past=R13/"analysis"/"confirmacion_verificada.json"
        check(past)
        seal(OUT/"design.json",[ROOT/k for k in ("PROTOCOL.md","risk53.py","run.sh","common53.py")]+
             [R13/"artifacts"/"fit_seal.json",R13/"artifacts"/"selection_seal.json",past])
        if (OUT/"complete.json").exists():
            check(OUT/"complete.json");return
        fit()
        jobs=[(r,p,i) for r in EVAL_IDS for p in ("main","replica") for i in (0,1)]
        frozen=OUT/"decisions_seal.json"
        if not frozen.exists():
            encode(sensor_roles("AB",PUBLIC),device);parallel(decide,jobs)
            seal(frozen,[OUT/"fit.json",*tree(OUT/"decisions"),*tree(OUT/"sensors")])
        check(frozen)
        encode(sensor_roles("AB",("judge","witness")),device);parallel(evaluate,jobs)
        summarize();seal(OUT/"complete.json",tree(OUT))
        print("Ensayo de riesgo terminado.",flush=True)


if __name__=="__main__":
    run()
