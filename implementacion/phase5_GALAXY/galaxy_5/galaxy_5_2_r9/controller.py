"""Compare every stored functional source with neutral construction under four previews."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from metric_r9 import LOSSES,branch_views,describe,similarities
from organism import Organism,accuracy,fit_visit,grade
from policy_r8 import charge,public_features,quality

METHODS=("delayed","arrival","raw",*LOSSES)
MARGINS=(0.,.02,.05)
THRESHOLDS=(.8125,.9375,1.)


def remembered(m,a):
    return a.op in ("reuse","wake") and m.touched[a.source]>=0


def representatives(m,e,t):
    mx,my,mt=e.memory
    keep=mt!=e.task
    actions=m.actions()
    groups={}
    for a in actions:
        source=a.source if remembered(m,a) else -1
        v=m.clone()
        v.apply(a,e.task,t)
        protect=quality(v.predict_tags(mt[keep],mx[keep]),my[keep]) if keep.any() else 0.
        lost=sum(s is not None and v.routes.get(tag) is None for tag,s in m.routes.items() if tag!=e.task)
        key=(round(protect,12),-lost,-int(a.victim>=0),-int(a.remove=="prune"),
             -int(a.op in ("reset","wake_reset")),t-m.touched.get(a.victim,t))
        if source not in groups or key>groups[source][0]:
            groups[source]=(key,a)
    available=[groups[s][1] for s in sorted(groups) if s!=-1]
    if -1 in groups:
        available.append(groups[-1][1])
    assert 1<=len(available)<=4
    return available,len(actions)


class BoundedMenu:
    def __init__(self,organism,options):
        self.m=organism
        self.options=options
    def actions(self):
        return list(self.options)
    def __getattr__(self,k):
        return getattr(self.m,k)


@dataclass
class Frame:
    actions:list
    n:int
    concrete:int
    historic:np.ndarray
    original:np.ndarray
    trained:np.ndarray
    query:np.ndarray
    proto:np.ndarray


def frame(m,e,t,prior):
    chosen,concrete=representatives(m,e,t)
    n=len(chosen)
    four=[chosen[i%n] for i in range(4)]
    _,x,_=public_features(BoundedMenu(m,four),e,t)
    value=prior.predict(x)
    prototypes=[]
    for a in four:
        v=m.clone()
        v.apply(a,e.task,t)
        prototypes.append(branch_views(v,v.routes.get(e.task)))
    return Frame(four,n,concrete,x,value,np.array([remembered(m,a) for a in four]),
                 describe(*e.support),np.stack(prototypes))


def model_inputs(x,original,trained,sim):
    # Arrays have shape [menus,4,...]. All candidates in a menu have the same public evidence.
    best=np.where(trained,sim,-np.inf).max(1,keepdims=True)
    best=np.where(np.isfinite(best),best,0.)
    return np.concatenate((x,original[...,None],trained[...,None],sim[...,None],
                          (sim-best)[...,None],(sim-sim.mean(1,keepdims=True))[...,None]),axis=-1)


def fit_values(rows,encoders):
    x,old,used,q,p,u,late,n=[np.concatenate([r[k] for r in rows]) for k in ("x","old","trained","q","p","u","late","n")]
    real=np.arange(4)[None,:]<n[:,None]
    valid=real&(n[:,None]>1)
    weights=np.broadcast_to(1/n[:,None],real.shape)[valid]
    weights/=weights.mean()
    result={}
    for method in METHODS:
        sim=np.zeros_like(old) if method in ("arrival","delayed") else similarities(q,p,method,encoders)
        feat=model_inputs(x,old,used,sim)
        target=late if method=="delayed" else u
        target=target-(target*real).sum(1,keepdims=True)/n[:,None]
        model=HistGradientBoostingRegressor(max_iter=85,max_leaf_nodes=12,min_samples_leaf=32,
                        learning_rate=.08,l2_regularization=1.,early_stopping=False,random_state=9150)
        model.fit(feat[valid],target[valid],sample_weight=weights)
        result[method]=model
    return result


def decision(f,method,threshold,models,encoders,*,rotate=False):
    if method=="r8_menu":
        return int(np.argmax(f.original[:f.n]))
    existing=np.flatnonzero(f.trained[:f.n])
    if method=="direct":
        if len(existing):
            best=max(existing,key=lambda i:(f.historic[i,1],f.historic[i,0],f.original[i]))
            if f.historic[best,1]>=threshold:
                return int(best)
        return int(np.argmax(f.original[:f.n]))
    s=np.zeros((1,4)) if method in ("arrival","delayed") else similarities(f.query[None],f.proto[None],method,encoders)
    if rotate and f.n>1:
        s=np.roll(s[:,:f.n],1,axis=1)[:,np.arange(4)%f.n]
    x=model_inputs(f.historic[None],f.original[None],f.trained[None],s)[0]
    scores=models[method].predict(x)[:f.n]
    if not np.isfinite(scores).all():
        raise FloatingPointError(method)
    best=int(np.argmax(scores))
    if len(existing) and not f.trained[best]:
        other=int(existing[np.argmax(scores[existing])])
        if scores[best]<=scores[other]+threshold:
            return other
    return best


def collect(stream,panels,cap,kind,prior,gen):
    m=Organism(cap,kind)
    data={k:[] for k in ("x","old","trained","q","p","u","late","n")}
    for t,e in enumerate(stream):
        f=frame(m,e,t,prior)
        values=[]
        old_tasks=sorted(set(m.routes)-{e.task})
        for a in f.actions[:f.n]:
            v=m.clone()
            v.apply(a,e.task,t)
            immediate=grade(v,panels,[e.task])[e.task]
            fit_visit(v,e)
            after=grade(v,panels,[e.task])[e.task]
            retain=np.mean(list(grade(v,panels,old_tasks).values())) if old_tasks else after
            cost=charge(v,a)
            values.append((.40*immediate+.20*after+.40*retain-cost,.60*after+.40*retain-cost))
        targets=np.array([values[i%f.n] for i in range(4)])
        vals=(f.historic,f.original,f.trained,f.query,f.proto,targets[:,0],targets[:,1],f.n)
        for k,v in zip(data,vals,strict=True):
            data[k].append(v)
        draw=gen.random()
        if draw<.40:
            i=int(gen.integers(f.n))
        elif draw<.70:
            i=decision(f,"direct",.9375,{}, {})
        else:
            i=decision(f,"r8_menu",0.,{}, {})
        m.apply(f.actions[i],e.task,t)
        fit_visit(m,e)
        m.check()
    return {k:np.asarray(v) for k,v in data.items()}
