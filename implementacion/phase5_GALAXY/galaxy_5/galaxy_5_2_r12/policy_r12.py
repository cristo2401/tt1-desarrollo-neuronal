"""Fit action advantages relative to R11, then select a legal plan with eight observed labels."""
from dataclasses import dataclass
import os

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from development import acquire, menu
from experiment import sha
from neurodev_galaxy2.durability import load_json
from organism_r10 import ActiveDevelopmentController
from world_r12 import ART

KINDS = ("trees","neural")
MARGINS = (0.,.005,.015)
SIMPLE = ("r11","strict","protect_r11","greedy")
ARMS = (*SIMPLE,"long","short","no_protect","no_grow")
LABELS = ("short","long")


def fit_one(kind,x,y,weight,device,offset):
    if kind=="trees":
        model = HistGradientBoostingRegressor(max_iter=115,max_leaf_nodes=14,min_samples_leaf=35,
            learning_rate=.065,l2_regularization=3.,early_stopping=False,random_state=1127+offset)
        model.fit(x,100*y,sample_weight=weight/weight.mean())
        return dict(kind=kind, model=model)
    center = np.average(x,axis=0,weights=weight)
    spread = np.maximum(np.sqrt(np.average((x-center)**2,axis=0,weights=weight)),.045)
    features = torch.tensor(np.clip((x-center)/spread,-7,7),dtype=torch.float32,device=device)
    targets = torch.tensor(100*y,dtype=torch.float32,device=device)
    probs = torch.tensor(weight/weight.sum(),dtype=torch.float32,device=device)
    ensemble = []
    for seed in (709,1853,5081):
        torch.manual_seed(seed+offset)
        gen = torch.Generator(device=device).manual_seed(seed+offset+129)
        model = nn.Sequential(nn.Linear(x.shape[1],48),nn.Tanh(),nn.Linear(48,24),nn.Tanh(),nn.Linear(24,1)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.01)
        for _ in range(650):
            ix = torch.multinomial(probs,192,True,generator=gen)
            pred = model(features[ix]).flatten()
            loss = torch.nn.functional.smooth_l1_loss(pred,targets[ix],beta=3.)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        ensemble.append([v.detach().cpu().numpy().copy() for v in model.parameters()])
    return dict(kind=kind,center=center,spread=spread,weights=ensemble)


def values(head,x):
    if head["kind"]=="trees":
        return head["model"].predict(x)/100
    z = np.clip((x-head["center"])/head["spread"],-7,7).astype(np.float32)
    preds = []
    for a,b,c,d,f,g in head["weights"]:
        hidden = np.tanh(np.tanh(z@a.T+b)@c.T+d)
        preds.append((hidden@f.T+g).ravel())
    return np.mean(preds,axis=0).astype(float)/100


@dataclass
class Decision:
    plan: object
    support: object
    rejects_branches: bool


class DevelopmentController:
    def __init__(self,acquisition,heads=None,config=None):
        self.acquisition,self.heads,self.config = acquisition,heads,config

    @classmethod
    def load(cls,calibrated=True):
        path = ART/"models"/"values.joblib"
        fit = ART/"fit_seal.json"
        if sha(path)!=load_json(fit)["files"][str(path)]:
            raise ValueError("development model integrity check failed")
        config = None
        if calibrated:
            selection = ART/"selection.json"
            frozen = load_json(ART/"selection_seal.json")["files"]
            if sha(selection)!=frozen[str(selection)] or sha(fit)!=frozen[str(fit)]:
                raise ValueError("calibration integrity check failed")
            config = load_json(selection)
        return cls(ActiveDevelopmentController.load(),joblib.load(path),config)

    def choose(self,frame,method="long",configuration=None):
        if method in SIMPLE:
            return {"r11":frame.legacy,"strict":frame.strict,"protect_r11":frame.guarded,"greedy":frame.greedy}[method]
        if method not in ("long","short","no_protect","no_grow"):
            raise ValueError(method)
        target = "short" if method=="short" else "long"
        config = configuration if configuration is not None else self.config[target]
        scores = values(self.heads[target][config["kind"]],frame.features)
        allowed = np.ones(len(frame.plans),dtype=bool)
        if method=="no_protect":
            allowed = np.array([p.kind!="adapt" for p in frame.plans])
        elif method=="no_grow" and any(p.kind!="grow" for p in frame.plans):
            allowed = np.array([p.kind!="grow" for p in frame.plans])
        scores[frame.legacy] = 0.
        best = int(np.argmax(np.where(allowed,scores,-np.inf)))
        if allowed[frame.legacy] and scores[best]<=config["margin"]:
            return frame.legacy
        return best

    def propose(self,model,visit,task,memory,pool,request,method="long"):
        paid = acquire(self.acquisition,model,visit,task,memory,pool,request)
        frame = menu(self.acquisition,model,visit,task,memory,paid.presented(pool))
        return Decision(frame.plans[self.choose(frame,method)],paid,frame.novel)


def save_models(models):
    path = ART/"models"/"values.joblib"
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(models,tmp,compress=3)
    os.replace(tmp,path)
