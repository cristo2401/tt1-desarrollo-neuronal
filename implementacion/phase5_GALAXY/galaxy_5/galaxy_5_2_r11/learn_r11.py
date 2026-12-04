"""Cost-sensitive fitted stopping from same-checkpoint counterfactual actions."""
import os

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from active_r10 import LabelOracle
from arena_r11 import ART, CAPACITIES, LABEL_COST, LEVELS, banks_for, environment, outside, rng, roles
from decision_r11 import FEATURES, QuerySession
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint, save_json
from organism import Organism, accuracy, fit_visit, grade
from organism_r10 import ActiveDevelopmentController
from streams import FIT_IDS

KINDS = ("trees","neural")
SCALES = (.5,1.,2.)
FIT_REPS = 10
HOLDOUT_REPS = 2
CORE = ("pool","current","extra")


def action_utility(model, action, event, visit, judge):
    twin = model.clone()
    twin.apply(action,event.task,visit)
    x,y = judge[event.task]
    arrival = accuracy(twin.predict(event.task,x),y)
    fit_visit(twin,event)
    acquired = accuracy(twin.predict(event.task,x),y)
    old = sorted(set(model.routes)-{event.task})
    retained = np.mean(list(grade(twin,judge,old).values())) if old else acquired
    return float(.5*arrival+.4*retained+.1*acquired)


def teacher_worker(rid):
    path = ART/"teacher"/(rid+".json")
    if path.exists():
        load_checkpoint(path,device=torch.device("cpu"))
        return rid
    banks = banks_for(rid,roles("A",(*CORE,"teacher")))
    acquisition = ActiveDevelopmentController.load()
    features,utilities,training,changed = [],[],[],[]
    for rep in range(FIT_REPS+HOLDOUT_REPS):
        regime = "biased" if rep%4==1 else "main"
        for order in (0,1):
            events = environment(rid,order,"TRAIN",regime,banks,rep)
            judge = outside(rid,order,"TRAIN",regime,banks,"teacher",256,rep)
            for cap in CAPACITIES:
                gen = rng("train path",rid,rep,order,cap)
                model = Organism(cap,"dynamic")
                for t,v in enumerate(events):
                    e = v.stream
                    session = QuerySession(acquisition,model,t,e.task,e.memory,v.pool_x,LabelOracle(v.pool_y).request)
                    states = []
                    for k in LEVELS:
                        session.advance(k)
                        states.append(session.assess())
                    acts = [s.action for s in states]
                    outcomes = {a:action_utility(model,a,e,t,judge) for a in dict.fromkeys(acts)}
                    features.append(np.stack([s.features for s in states[:2]]))
                    utilities.append([outcomes[a] for a in acts])
                    changed.append([acts[0]!=acts[1],acts[1]!=acts[2],acts[0]!=acts[2]])
                    training.append(rep<FIT_REPS)
                    choices = model.actions() if gen.random()<.12 else acts
                    action = choices[int(gen.integers(len(choices)))]
                    model.apply(action,e.task,t)
                    fit_visit(model,e)
                    model.check()
    save_checkpoint(path,dict(features=torch.tensor(np.stack(features)),utility=torch.tensor(utilities,dtype=torch.float64),
                         fit=torch.tensor(training),changed=torch.tensor(changed),reader=rid))
    return rid


def fit_head(kind, x, y, offset, device):
    target = y*100
    if kind=="trees":
        m = HistGradientBoostingRegressor(learning_rate=.055,max_iter=80,max_leaf_nodes=8,min_samples_leaf=36,
                                         l2_regularization=8.,early_stopping=False,random_state=8213+offset)
        m.fit(x,target)
        return dict(kind=kind,model=m)
    mean = x.mean(0)
    scale = np.maximum(x.std(0),.04)
    data = torch.tensor(np.clip((x-mean)/scale,-6,6),dtype=torch.float32,device=device)
    label = torch.tensor(target,dtype=torch.float32,device=device)
    weights = []
    for seed in (677,1429,2399):
        torch.manual_seed(seed+offset)
        generator = torch.Generator(device=device).manual_seed(seed+offset+73)
        model = nn.Sequential(nn.Linear(x.shape[1],32),nn.Tanh(),nn.Linear(32,1)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
        for _ in range(512):
            ix = torch.randint(len(label),(128,),generator=generator,device=device)
            loss = (model(data[ix]).flatten()-label[ix]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite stopping value")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        weights.append([a.detach().cpu().numpy().copy() for a in model.parameters()])
    return dict(kind=kind,mean=mean,scale=scale,weights=weights)


def predict(head, x):
    x = np.atleast_2d(x)
    if head["kind"]=="trees":
        return head["model"].predict(x)/100
    f = np.clip((x-head["mean"])/head["scale"],-6,6).astype(np.float32)
    values = [(np.tanh(f@a.T+b)@c.T+d).flatten() for a,b,c,d in head["weights"]]
    return np.mean(values,axis=0).astype(float)/100


def fit_stoppers(device):
    path = ART/"models"/"stop.joblib"
    parts = [load_checkpoint(ART/"teacher"/(rid+".json"),device=torch.device("cpu")) for rid in FIT_IDS]
    x,u,fit,changed = [np.concatenate([part[key].numpy() for part in parts]) for key in ("features","utility","fit","changed")]
    groups = np.concatenate([np.full(len(part["fit"]),i%4) for i,part in enumerate(parts)])
    gain12 = u[:,2]-u[:,1]
    models,diagnostics = {},{}
    for kind in KINDS:
        oof = np.zeros(len(u))
        for fold in range(4):
            train = fit&(groups!=fold)
            test = fit&(groups==fold)
            future = fit_head(kind,x[train,1],gain12[train],fold,device)
            oof[test] = predict(future,x[test,1])
        head12 = fit_head(kind,x[fit,1],gain12[fit],41,device)
        oof[~fit] = predict(head12,x[~fit,1])
        # Expected value of buying four now, retaining the option to buy four more at twelve.
        gain8 = u[:,1]-u[:,0]+np.maximum(oof-4*LABEL_COST,0)
        head8 = fit_head(kind,x[fit,0],gain8[fit],83,device)
        models[kind] = {8:head8,12:head12}
        checks = {}
        for j,(head,target) in enumerate(((head8,gain8),(head12,gain12))):
            estimate = predict(head,x[~fit,j])
            checks[str(LEVELS[j])] = dict(rmse=float(np.mean((estimate-target[~fit])**2)**.5),
                                 constant_rmse=float(np.mean((target[~fit]-target[fit].mean())**2)**.5),
                                 mean=float(target[~fit].mean()),predicted_mean=float(estimate.mean()))
        diagnostics[kind] = checks
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(models,tmp,compress=3)
    os.replace(tmp,path)
    save_json(ART/"models"/"training.json",dict(training_checkpoints=int(fit.sum()),check_checkpoints=int((~fit).sum()),
             action_changes=changed[fit].sum(0).tolist(),changed_more_than_two_points=(np.abs(u[fit,2]-u[fit,0])>.02).sum().item(),
             diagnostics=diagnostics,training_readers=FIT_IDS,features=FEATURES,folds=4,neural_seeds=3,loss_price=LABEL_COST))
