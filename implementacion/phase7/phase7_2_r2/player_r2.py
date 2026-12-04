"""An executable menu and bounded public memory for estimating the advantage of a structural action."""
from dataclasses import replace
import numpy as np
from learner71 import COMPASS, distribution
from organism import Action
from development_r1 import (PlayerR1, FEATURES as LEGACY_FEATURES, commit as legacy_commit, features as legacy_features,
                            local_weights, responding_source)
from design_r2 import OBS_WINDOW

PUBLIC_METRICS=("masa","entropia","retorno","exitos","perdidas","retorno_accion_frecuente",
                "retorno_otra_accion","ventaja_uniforme_ips","muestra_efectiva_ips","confianza")
FEATURES=(*LEGACY_FEATURES,"plazas_libres","residentes_sin_ruta","etiqueta_sin_rama","rutas_ajenas_en_victima",
          "victima_es_fuente","distancia_media","distancia_maxima",
          *(suffix+"_"+field for suffix in ("conocido","nuevo") for field in PUBLIC_METRICS))

class Member(PlayerR1):
    def __init__(self,cap,identity):
        super().__init__(cap,identity)
        self.window=[]
        self.anchor_inputs=np.empty((0,6))

    def practice(self,trace):
        super().practice(trace)
        p=trace["p"]
        a=trace["action"]
        q=p[np.arange(len(p)),a]
        entry=np.column_stack((trace["x"][:,2:8],q,p.max(1),a==p.argmax(1),
                               -(p*np.log(np.maximum(p,1e-15))).sum(1),trace["reward"]))
        self.window=(self.window+[entry])[-OBS_WINDOW:]

    def fix_reference(self):
        observed=np.concatenate(self.window)
        self.anchor_inputs=observed[np.linspace(0,len(observed)-1,64,dtype=int),:6].copy()

    def snapshot(self):
        return dict(super().snapshot(),window=[w.tolist() for w in self.window],
                    anchor_inputs=self.anchor_inputs.tolist())

    @classmethod
    def restore(cls,state):
        m=super().restore(state)
        m.window=[np.asarray(w,dtype=float) for w in state["window"]]
        m.anchor_inputs=np.asarray(state["anchor_inputs"],dtype=float).reshape(-1,6)
        return m

def configure_start(m,setup):
    """Create matched capacities without changing the behavior learned in A."""
    for h in m.body.heads:
        if len(h.live)!=1 or h.cold:
            raise ValueError("se esperaba una rama educada")
        h.capacity=1 if setup=="unica" else 2
        if setup=="inactiva":
            old=h.live[h.routes[m.tag]].copy()
            a=Action("grow",h.serial)
            h.apply(a,m.tag,m.age//4)
            h.live[a.source]=old
            m.guard_source=a.source
        h.check()
    if setup not in ("libre","inactiva","unica"):
        raise ValueError(setup)

def layout(model,review):
    _,tag,_,plan,_,_=review
    h=model.body.heads[0]
    candidates=[a for a in h.actions() if a.op=="grow"]
    def key(a):
        collateral=sum(s==a.victim for t,s in h.routes.items() if t!=tag)
        used=int(a.victim in h.routes.values())
        return (a.victim>=0,collateral,used,a.remove=="prune",a!=plan.action,h.touched.get(a.victim,-1),a.victim)
    chosen=min(candidates,key=key)
    other=sum(s==chosen.victim for t,s in h.routes.items() if t!=tag)
    return chosen,dict(free=h.capacity-len(h.live),idle=sum(s not in h.routes.values() for s in h.live),
                       new_tag=h.routes.get(tag) not in h.live,other_at_risk=other)

def metrics(rows,mask):
    n=int(mask.sum())
    if not n:
        return [0.]*len(PUBLIC_METRICS)
    q,peak,greedy,ent,r=rows[mask,6:].T
    greedy=greedy.astype(bool)
    # Clipped importance sampling compares hypothetical uniform play to the observed behavior.
    w=np.minimum(8.,.25/np.maximum(q,1e-9))
    return [n/len(rows),ent.mean(),r.mean(),(r>0).mean(),(r<0).mean(),r[greedy].mean() if greedy.any() else 0.,
            r[~greedy].mean() if (~greedy).any() else 0.,np.average(r,weights=w)-r.mean(),
            w.sum()**2/(n*np.square(w).sum()),peak.mean()]

def observe(model,trace,review):
    base=legacy_features(model,trace,review)
    a,info=layout(model,review)
    if len(model.anchor_inputs)!=64 or len(model.window)!=OBS_WINDOW:
        raise ValueError("falta contexto público previo")
    rows=np.concatenate(model.window)
    dist=np.linalg.norm(rows[:,None,:6]-model.anchor_inputs[None,:,:],axis=2).min(1)
    novel=dist>.5
    original=responding_source(model,trace["signature"])
    v=np.r_[base,info["free"],info["idle"],float(info["new_tag"]),info["other_at_risk"],int(a.victim==original),
            dist.mean(),dist.max(),metrics(rows,~novel),metrics(rows,novel)]
    assert len(v)==len(FEATURES) and np.isfinite(v).all()
    return v,info

def rule(x):
    j=len(LEGACY_FEATURES)
    return "explorar" if x[j+2] and not x[j+3] and x[5]>.18 else "reusar"

def execute(model,trace,review,choice):
    if choice in ("r13","gradual","reusar"):
        return legacy_commit(model,trace,review,choice)
    if choice not in ("copia","explorar"):
        raise ValueError(choice)
    a,_=layout(model,review)
    router,tag,visit,plan,mem,slope=review
    adjusted=(router,tag,visit,replace(plan,action=a),mem,slope)
    before=local_weights(model,responding_source(model,trace["signature"]))
    ev=legacy_commit(model,trace,adjusted,"copia" if choice=="copia" else "brusca")
    if choice=="explorar":
        # Both base heads include a fixed skip x[1]. Cancel it together with the learned common weights.
        for head in model.body.heads:
            neutral=-head.common.copy()
            neutral[1]-=1.
            head.live[a.source]=neutral
            head.check()
        x=trace["x"]
        common=np.column_stack([h.common for h in model.body.heads])
        old=distribution(x[:,1,None]+x@(common+before),COMPASS)
        new=distribution(x[:,1,None]+x@(common+local_weights(model,a.source)),COMPASS)
        assert np.allclose(new,.25,atol=1e-14,rtol=0)
        ev["site_tv"]=float(.5*np.abs(new-old).sum(1).mean())
    ev.update(choice=choice,native=plan.action.op,native_source=plan.action.source,
              native_victim=plan.action.victim,native_removal=plan.action.remove)
    return ev
