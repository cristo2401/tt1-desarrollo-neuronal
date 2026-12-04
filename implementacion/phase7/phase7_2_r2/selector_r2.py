"""Fitted counterfactual ΔA and ΔB, two public validation stages and a frozen deployable menu."""
import os
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from design_r2 import (ACTIONS,KNOWN,SETUPS,SIZES,GROUP,OUT,group_file,read_group,load_json,save_json,sha)
from player_r2 import FEATURES

MODELS=("constante","ridge","bosque4","bosque7")

def dataset(panel):
    x,y,strata=[],[],[]
    for w,world in enumerate(KNOWN):
        for first in range(0,SIZES[panel],GROUP):
            for r in read_group(group_file("gemelos",world,panel,first))["rows"]:
                x.append(r["arms"]["reusar"]["events"][0]["features"])
                vals=np.array([np.asarray(r["arms"][a]["scores"])[2:,:2].mean(0) for a in ACTIONS])
                y.append(vals[1:]-vals[0])
                strata.append(3*w+SETUPS.index(r["setup"]))
    return np.array(x),np.array(y),np.array(strata)

def fit_estimator(name,x,y):
    if name=="constante":
        return dict(name=name,mean=y.mean(0))
    if name=="ridge":
        center=x.mean(0); scale=np.maximum(x.std(0),1e-6)
        z=(x-center)/scale
        weights=np.linalg.solve(z.T@z+96*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
        return dict(name=name,mean=y.mean(0),center=center,scale=scale,weights=weights)
    depth=int(name[-1])
    forest=ExtraTreesRegressor(n_estimators=48,max_depth=depth,min_samples_leaf=12,random_state=720207,
                               n_jobs=1).fit(x,y)
    trees=[tree.tree_ for tree in forest.estimators_]
    offsets=np.cumsum([0]+[t.node_count for t in trees[:-1]])
    def children(attr):
        return np.concatenate([np.where(getattr(t,attr)<0,-1,getattr(t,attr)+offset)
                               for t,offset in zip(trees,offsets,strict=True)])
    est=dict(name=name,depth=depth,roots=offsets,left=children("children_left"),right=children("children_right"),
             feature=np.concatenate([t.feature for t in trees]),threshold=np.concatenate([t.threshold for t in trees]),
             value=np.concatenate([t.value[:,:,0] for t in trees]))
    if not np.allclose(predict(est,x),forest.predict(x),atol=1e-10):
        raise ValueError("el bosque exportado difiere del modelo ajustado")
    return est

def predict(model,x):
    x=np.atleast_2d(x)
    if x.shape[1]!=len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("vector público inválido")
    if model["name"]=="constante":
        return np.tile(model["mean"],(len(x),1))
    if model["name"]=="ridge":
        return model["mean"]+((x-model["center"])/model["scale"])@model["weights"]
    # sklearn casts input to float32 when fitting and traversing a decision tree.
    x=x.astype(np.float32)
    nodes=np.broadcast_to(model["roots"],(len(x),len(model["roots"])))
    row=np.arange(len(x))[:,None]
    for _ in range(model["depth"]):
        left=model["left"][nodes]
        take_left=x[row,model["feature"][nodes]]<=model["threshold"][nodes]
        nodes=np.where(left<0,nodes,np.where(take_left,left,model["right"][nodes]))
    return model["value"][nodes].mean(axis=1)

def decisions(pred,risk,threshold):
    val=pred.mean(2)-risk*np.maximum(0.,-pred[:,:,0]-2.)
    return np.where(val.max(1)>threshold,val.argmax(1)+1,0)

class Controller:
    def __init__(self,spec,bank):
        self.spec=spec
        self.model=None if spec["model"]=="reuso" else bank[spec["menu"]+"/"+spec["model"]]
    def indices(self,x):
        if self.model is None:
            return np.zeros(len(x),dtype=int)
        values=predict(self.model,x).reshape(len(x),-1,2)
        return decisions(values,self.spec["risk"],self.spec["threshold"])
    def choose(self,x):
        return ACTIONS[self.indices(np.atleast_2d(x))[0]]

def merit(outcome,strata,growth):
    # Each game and starting anatomy has the same weight; penalize an average retention loss in any stratum.
    averages=np.stack([outcome[strata==i].mean(0) for i in np.unique(strata)])
    return float(averages.mean()-1.5*np.maximum(0.,-averages[:,0]-1.).mean()-.5*np.mean(growth))

def shortlist():
    x,y,_=dataset("ajuste")
    xv,yv,strata=dataset("seleccion")
    bank,finalists,all_options={},{},[]
    for menu,k,prefix in (("completo",2,"f"),("sin_explorar",1,"c")):
        options=[]
        values=np.concatenate((np.zeros((len(xv),1,2)),yv[:,:k]),1)
        for model in MODELS:
            est=fit_estimator(model,x,y[:,:k].reshape(len(x),-1))
            bank[menu+"/"+model]=est
            pred=predict(est,xv).reshape(len(xv),k,2)
            best=None
            for risk in (.5,1.5):
                for threshold in (1.5,3.,6.):
                    ids=decisions(pred,risk,threshold)
                    obs=values[np.arange(len(ids)),ids]
                    score=merit(obs,strata,ids!=0)
                    entry=dict(menu=menu,model=model,risk=risk,threshold=threshold,offline=score,
                               changes=int((ids!=0).sum()))
                    all_options.append(entry)
                    if best is None or (score,-entry["changes"])>(best["offline"],-best["changes"]):
                        best=entry
            options.append(best)
        options.sort(key=lambda v:(-v["offline"],v["changes"],MODELS.index(v["model"])))
        for j,v in enumerate(options[:2]):
            finalists[prefix+str(j)]=v
    weights=OUT/"estimadores.joblib"
    tmp=weights.with_suffix(".pending")
    joblib.dump(bank,tmp,compress=3)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp,weights)
    save_json(OUT/"aspirantes.json",dict(choices=finalists,features=FEATURES,weights_sha=sha(weights),
              training_rows=len(x),selection_rows=len(xv),alternatives=all_options))

@lru_cache(maxsize=2)
def read_policies(stage):
    obj=load_json(OUT/(stage+".json"))
    file=OUT/"estimadores.joblib"
    if sha(file)!=obj["weights_sha"] or list(FEATURES)!=obj["features"]:
        raise ValueError("modelo o versión de los sensores incorrectos")
    bank=joblib.load(file)
    return {k:Controller(v,bank) for k,v in obj["choices"].items()}

def freeze_selection():
    obj=load_json(OUT/"aspirantes.json")
    alts=obj["choices"]
    rows=[]
    for w,world in enumerate(KNOWN):
        for first in range(0,SIZES["ensayo"],GROUP):
            rows.extend((r,w*3+SETUPS.index(r["setup"])) for r in read_group(group_file("liga",world,"ensayo",first))["rows"])
    strata=np.array([c for _,c in rows])
    leaderboard={}
    for name in alts:
        gains=[]; growth=[]
        for r,_ in rows:
            v=r["arms"][name]
            gains.append(np.array(v["scores"][-1][:2])-r["arms"]["reusar"]["scores"][-1][:2])
            growth.append(np.mean([e["op"]=="grow" for e in v["events"]]))
        leaderboard[name]=dict(score=merit(np.array(gains),strata,growth),growth=float(np.mean(growth)))
    chosen={}
    for target,menu in (("aprendido","completo"),("sin_explorar","sin_explorar")):
        pool=[k for k in alts if alts[k]["menu"]==menu]
        maximum=max([0.]+[leaderboard[k]["score"] for k in pool])
        if maximum<=.10:
            spec=dict(menu=menu,model="reuso",risk=0.,threshold=0.,finalist="reusar")
        else:
            name=min((k for k in pool if leaderboard[k]["score"]>=maximum-.10),
                     key=lambda k:(leaderboard[k]["growth"],MODELS.index(alts[k]["model"])))
            spec=dict(**alts[name],finalist=name)
        chosen[target]=spec
    save_json(OUT/"congelado.json",dict(choices=chosen,weights_sha=obj["weights_sha"],features=FEATURES,
              league_validation=leaderboard,validation_rows=len(rows)))
