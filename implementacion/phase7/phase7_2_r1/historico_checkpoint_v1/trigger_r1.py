"""Learning a deployable estimate of two counterfactual advantages, with validation by whole leagues."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from design_r1 import ACTIONS, ROOT, OUT, GAMES, PANELS, GROUP, path, load_json, save_json, digest
from development_r1 import FEATURES

MODELS=("constante","ridge","arboles")
THRESHOLDS=(0.,1.5,3.,6.)
FEE=.5

def examples(panel):
    xx, yy = [], []
    for game in GAMES:
        for first in range(0,PANELS[panel],GROUP):
            data=load_json(path("gemelos",game,panel,first))
            for row in data["rows"]:
                xx.append(row["features"])
                outcomes=[np.asarray(row["actions"][a]["scores"])[2:,:2].mean() for a in ACTIONS]
                yy.append(np.asarray(outcomes[1:])-outcomes[0])
    return np.array(xx),np.array(yy)

def candidates(x,y):
    center=x.mean(0)
    scale=np.maximum(x.std(0),1e-6)
    z=(x-center)/scale
    w=np.linalg.solve(z.T@z+64*np.eye(z.shape[1]), z.T@(y-y.mean(0)))
    yield dict(model="constante",mean=y.mean(0).tolist())
    yield dict(model="ridge",mean=y.mean(0).tolist(),center=center.tolist(),scale=scale.tolist(),weights=w.tolist())
    fit=ExtraTreesRegressor(n_estimators=40,max_depth=4,min_samples_leaf=8,random_state=7201,n_jobs=1).fit(x,y)
    trees=[]
    for model in fit.estimators_:
        t=model.tree_
        trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),
                          threshold=t.threshold.tolist(),value=t.value[:,:,0].tolist()))
    tree_spec=dict(model="arboles",trees=trees)
    assert np.allclose(Frozen(dict(**tree_spec,threshold=0)).predict(x),fit.predict(x))
    yield tree_spec

class Frozen:
    def __init__(self,spec):
        self.spec=spec
        self.model=spec["model"]
        self.threshold=spec["threshold"]
        if self.model in ("ridge","constante"):
            self.mean=np.array(spec["mean"])
        if self.model=="ridge":
            self.center,self.scale,self.w=(np.array(spec[k]) for k in ("center","scale","weights"))
        if self.model=="arboles":
            self.trees=[{k:np.asarray(v) for k,v in tree.items()} for tree in spec["trees"]]

    def predict(self,x):
        x=np.atleast_2d(x)
        if not np.isfinite(x).all() or x.shape[1]!=len(FEATURES):
            raise ValueError("observación previa al disparo inválida")
        if self.model=="constante":
            return np.tile(self.mean,(len(x),1))
        if self.model=="ridge":
            return self.mean+(x-self.center)/self.scale@self.w
        pred=np.zeros((len(x),2))
        for tree in self.trees:
            nodes=np.zeros(len(x),dtype=int)
            for _ in range(4):
                left=tree["left"][nodes]
                branch=x[np.arange(len(x)),tree["feature"][nodes]]<=tree["threshold"][nodes]
                nodes=np.where(left<0,nodes,np.where(branch,left,tree["right"][nodes]))
            pred+=tree["value"][nodes]
        return pred/len(self.trees)

    def choose(self,x):
        return ACTIONS[self.indices(np.atleast_2d(x))[0]]

    def indices(self,x):
        pred=self.predict(x)
        return np.where(pred.max(1)>self.threshold,pred.argmax(1)+1,0)

def fit():
    x,y=examples("desarrollo")
    xv,yv=examples("seleccion")
    utility=np.column_stack((np.zeros(len(yv)),yv))
    options=[]
    for spec in candidates(x,y):
        for threshold in THRESHOLDS:
            f=Frozen(dict(**spec,threshold=threshold))
            ids=f.indices(xv)
            realized=utility[np.arange(len(ids)),ids]
            options.append((f,float((realized-FEE*(ids!=0)).mean()),float(realized.mean()),np.bincount(ids,minlength=3).tolist()))
    best=max(score for _,score,_,_ in options)
    eligible=[v for v in options if v[1]>=best-.25]
    winner=min(eligible,key=lambda v:(MODELS.index(v[0].model),-v[0].threshold))[0]
    out=dict(**winner.spec,features=list(FEATURES),objective="media A/B en 16, 32 y 64",
             training_members=len(x),selection_members=len(xv),
             alternatives=[dict(model=f.model,threshold=f.threshold,utility=score,raw_gain=raw,actions=counts)
                           for f,score,raw,counts in options])
    save_json(OUT/"controlador.json",out,exclusive=True)
