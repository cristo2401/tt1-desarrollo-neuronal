"""Physical R13 decisions, neutral residual insertion, and public-only pre-decision features."""
from copy import deepcopy
import numpy as np
from anatomy53 import padded_memory, select
from learner71 import Life, SUPPORT, signal, distribution, COMPASS
from life53 import Router
from risk53 import policy
from design_r1 import RAMP

FEATURES = ("capacidad", "residentes", "archivadas", "rutas_vivas", "edad", "distancia_contexto",
            "entropia", "retorno_medio", "dispersion_recompensa", "norma_gradiente", "norma_rama",
            "cambio_en_entradas", "victima_prevista", "r13_crece", "r13_protege", "distancia_soporte",
            "fraccion_contexto_0", "fraccion_contexto_1", "norma_todavia_compartida")

class PlayerR1(Life):
    def __init__(self, cap, identity):
        super().__init__("dinamico",cap,str(identity),"brujula")
        self.reference = np.zeros((8,2))
        self.new_source = -1
        self.born_at = -1

    def snapshot(self):
        return dict(super().snapshot(), memory=deepcopy(self.memory), reference=self.reference.tolist(), new_source=self.new_source, born_at=self.born_at)

    @classmethod
    def restore(cls, state):
        self = super().restore(state)
        self.reference = np.array(state["reference"])
        self.new_source, self.born_at = state["new_source"], state["born_at"]
        return self

    def clone(self):
        return type(self).restore(self.snapshot())

    @property
    def gate(self):
        return 1. if self.new_source < 0 else min(1., (self.age-self.born_at)/RAMP)

    def views(self):
        w, proto, first, tags = super().views()
        if self.new_source >= 0:
            h = self.body.heads[0]
            local = local_weights(self,self.new_source)
            common = np.column_stack([head.common for head in self.body.heads])
            effective = common + (self.reference + self.gate*(local-self.reference))
            for i,tag in enumerate(tags):
                if h.routes[tag] == self.new_source:
                    w[i] = effective
        return w, proto, first, tags

    def practice(self, trace):
        # The historical score gradient used the actual gated policy. Chain rule on its local head.
        source, g = self.new_source, self.gate
        if source >= 0:
            old = local_weights(self,source)
        super().update(trace,structure=False)
        if source >= 0:
            for bit,h in enumerate(self.body.heads):
                h.live[source] = old[:,bit] + g*(h.live[source]-old[:,bit])
            if self.gate == 1.:
                self.new_source = -1
                self.born_at = -1
                self.reference.fill(0.)

def local_weights(model, source):
    return np.column_stack([h.live[source] for h in model.body.heads])

def proposal(model,trace):
    """Consume the same on-policy update as R13; its native preview sees the preceding reservoir."""
    memory = [r[:3] for r in model.memory]
    _, slope = signal(trace,model.base,model.code)
    targets = np.clip(trace["z"]+np.clip(.6*slope,-1.,1.),-2.,2.)
    model.practice(trace)
    if model.age % 4 or model.new_source >= 0:
        raise ValueError("consulta fuera de cadencia o transición previa incompleta")
    visit = model.age//4
    bit = (visit-1)%2
    router = Router.restore(model.router.snapshot())
    tag = router.resolve(0,trace["signature"],True)
    mem = padded_memory(memory,bit)
    plan = select(model.body.heads[bit],visit,tag,mem,trace["x"][SUPPORT],targets[SUPPORT,bit],"paired",policy())
    return router,tag,visit,plan,mem,slope

def grow_action(model, plan):
    head = model.body.heads[0]
    if plan.action.op == "grow":
        return plan.action
    choices = [a for a in head.actions() if a.op=="grow"]
    return min(choices,key=lambda a:(a.victim>=0,head.touched.get(a.victim,-1),
                                      a.remove=="prune",a.victim))

def responding_source(model, signature):
    _, protos, _, tags = model.views()
    j = int(np.abs(protos-signature).sum(1).argmin())
    return model.body.heads[0].routes[tags[j]]

def features(model,trace,review):
    _,tag,_,plan,_,slope = review
    h = model.body.heads[0]
    sig = trace["signature"]
    protos = list(model.router.prototypes.values())
    distances = [.5*np.abs(p-sig).sum() for p in protos]
    x,p = trace["x"],trace["p"]
    a = grow_action(model,plan)
    source = responding_source(model,sig)
    past = np.array([r[0] for r in model.memory])
    values = [h.capacity,len(h.live),len(h.cold),sum(s in h.live for s in h.routes.values()),
              model.age/64,min(distances,default=1.), -(p*np.log(np.maximum(p,1e-15))).sum(1).mean(),
              trace["reward"].mean(),trace["reward"].std(),np.linalg.norm(x.T@slope/len(x)),
              np.linalg.norm(local_weights(model,source)),np.linalg.norm(np.diff(x,axis=0),axis=1).mean(),
              int(a.victim>=0),int(plan.action.op=="grow"),int(plan.protect),
              np.linalg.norm(x.mean(0)-past.mean(0)),sig[0],sig[1],
              np.linalg.norm(np.column_stack([head.common for head in model.body.heads]))]
    return np.asarray(values,dtype=float)

def physical(model):
    h = model.body.heads[0]
    return dict(live=sorted(h.live),cold=sorted(h.cold),routes={str(k):v for k,v in h.routes.items()},
                active=32,total=16*(1+len(h.live)+len(h.cold)),transition=int(model.new_source>=0)*16)

def commit(model, trace, review, choice):
    router,tag,visit,plan,mem,_ = review
    before=physical(model)
    original=responding_source(model,trace["signature"])
    previous=local_weights(model,original)
    # Source policy TV at the intervention site, independent of collateral rerouting.
    x=trace["x"]
    common=np.column_stack([h.common for h in model.body.heads])
    z_old=x[:,1,None] + x@(common+previous)
    action=None
    restored=[]
    if choice=="r13":
        action=plan.action
        model.router=Router.restore(router.snapshot())
        model.guard=model.body.commit(plan,tag,visit,mem)
        model.guard_source,model.tag=action.source,tag
    elif choice in ("gradual","brusca","copia","reconectar"):
        action=grow_action(model,plan)
        model.router=Router.restore(router.snapshot())
        for b,h in enumerate(model.body.heads):
            h.apply(action,tag,visit)
            if choice!="brusca":
                h.live[action.source]=previous[:,b].copy()
            if choice=="reconectar" and action.victim==original:
                for old_tag,src in before["routes"].items():
                    if src==original and int(old_tag)!=tag:
                        h.routes[int(old_tag)]=action.source
                        if b==0:
                            restored.append(old_tag)
            h.check()
        model.guard=np.eye(16)
        model.tag,model.guard_source=tag,action.source
        if choice in ("gradual","reconectar"):
            model.new_source,model.born_at=action.source,model.age
            model.reference[:]=previous
    elif choice=="solo_ruta":
        from organism import Action
        action=Action("reuse",original)
        model.router=Router.restore(router.snapshot())
        for h in model.body.heads:
            h.apply(action,tag,visit)
            h.check()
        model.tag,model.guard_source,model.guard=tag,original,np.eye(16)
    elif choice!="reusar":
        raise ValueError(choice)
    after=physical(model)
    new=action.source if action else original
    new_w=local_weights(model,new)
    z_new=x[:,1,None]+x@(common+new_w)
    tv=float(.5*np.abs(distribution(z_old,COMPASS)-distribution(z_new,COMPASS)).sum(1).mean())
    inaccessible=[k for k,v in before["routes"].items() if v in before["live"] and
                  after["routes"].get(k) not in after["live"]]
    reassigned=[k for k,v in before["routes"].items() if v in before["live"] and
                after["routes"].get(k) in after["live"] and after["routes"][k]!=v]
    return dict(choice=choice,native=plan.action.op,op=action.op if action else "reusar",
                native_source=plan.action.source,native_victim=plan.action.victim,native_removal=plan.action.remove,
                target=tag,source=new,prior_source=original,victim=action.victim if action else -1,
                removal=action.remove if action else "none",lost_resident=sorted(set(before["live"])-set(after["live"])),
                old_cold_erased=sorted(set(before["cold"])-set(after["cold"])-set(after["live"])),
                lost_routes=inaccessible,reassigned=reassigned,restored_routes=restored,site_tv=tv,before=before,after=after)
