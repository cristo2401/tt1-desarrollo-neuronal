"""Equal-width counterfactual previews and two bit readouts on one R8 physical anatomy."""
from dataclasses import dataclass
import numpy as np
from development import Plan
from organism import Organism
from active_r10 import observed_cells
from policy_r13 import PRIMARY
from risk53 import policy

MAX_ACTIONS=16
WIDTH=4
REPLAY=48
CODES={2:np.array([[-1.,-1.],[1.,1.]]),3:np.array([[-1.,-1.],[1.,-1.],[-1.,1.]]),
       4:np.array([[-1.,-1.],[1.,-1.],[-1.,1.],[1.,1.]])}


def padded_memory(rows,bit):
    x=np.zeros((REPLAY,8)); y=np.zeros(REPLAY); tags=np.full(REPLAY,-1)
    n=len(rows)
    if n:
        x[:n]=[r[0] for r in rows];y[:n]=[r[1][bit] for r in rows];tags[:n]=[r[2] for r in rows]
    return x,y,tags


def route_weights(m,tags):
    lookup={k:m.weights(k) for k in m.touched}
    zero=np.zeros(8)
    return np.stack([lookup.get(m.routes.get(int(t)),zero) for t in tags])


def predict_memory(m,x,tags):
    return x[:,1]+x@m.common+np.einsum("ij,ij->i",x,route_weights(m,tags))


def quality(z,y,keep=None,default=1.):
    if keep is not None:
        if not np.any(keep):return default
        z,y=z[keep],y[keep]
    return 1.-float(np.minimum(np.square(z-y),4).mean())/4


def accuracy(z,y):
    return float(np.mean((z>0)==(y>0)))


def masked_acc(z,y,keep,fallback):
    return accuracy(z[keep],y[keep]) if keep.any() else fallback


def regular(m,a):
    return a.op in ("reuse","wake") and m.touched[a.source]>=0


def representatives53(m,task,t,mx,my,mt):
    legal=m.actions()
    if len(legal)>MAX_ACTIONS:raise ValueError("physical menu exceeds declared budget")
    old=mt!=task
    old&=mt>=0
    best={}
    for j in range(MAX_ACTIONS):
        a=legal[j%len(legal)]
        child=m.clone();child.apply(a,task,t)
        logits=predict_memory(child,mx,mt)
        value=quality(logits,my,old,0.)
        lost=sum(src is not None and child.routes.get(k) is None for k,src in m.routes.items() if k!=task)
        key=(round(value,12),-lost,-int(a.victim>=0),-int(a.remove=="prune"),-int(a.op in ("reset","wake_reset")),
             t-m.touched.get(a.victim,t))
        source=a.source if regular(m,a) else -1
        if j<len(legal) and (source not in best or key>best[source][0]):
            best[source]=(key,a)
    return [best[k][1] for k in sorted(best) if k!=-1]+[best[-1][1]]


def gradient(x,y,rx,ry,logits,replay,same,valid):
    err=(replay-ry)*valid
    new=x.T@(logits-y)
    n=len(x)+valid.sum()
    return np.r_[-.09*(new+rx.T@err),-.36*(new+rx.T@(err*same))]/n


def guard_for(mx,mt,task,same):
    keep=(mt>=0)&(mt!=task)
    jac=np.concatenate((mx,mx*same[:,None]),axis=1)*keep[:,None]
    return np.linalg.solve(np.eye(16)+12*(jac.T@jac)/max(1,int(keep.sum())),np.eye(16))


@dataclass
class Preview:
    plans:list
    features:np.ndarray
    legal:np.ndarray
    protected:np.ndarray
    sibling:np.ndarray
    legacy:int
    greedy:int
    fresh:np.ndarray


def preview(m,t,task,memory,sx,sy,native):
    mx,my,mt=memory; valid=mt>=0; other=valid&(mt!=task)
    old=predict_memory(m,mx,mt); prev=quality(old,my,other)
    old_acc=masked_acc(old,my,other,1.)
    tags=np.unique(mt[other]); old_routes=[branch for k,branch in m.routes.items() if k!=task]
    options=representatives53(m,task,t,mx,my,mt); n=len(options)
    opts=[options[i%n] for i in range(4)]
    costs=[]; rows=[]; extras=[]; trial_values=[[],[]]; scans=[[],[]]
    for a in opts:
        v=m.clone();v.apply(a,task,t)
        new=not regular(m,a)
        l=v.live[a.source]; common=v.common
        same=np.array([v.routes.get(int(k))==a.source for k in mt])
        z=sx[:,1]+sx@(common+l);rz=predict_memory(v,mx,mt)
        d=gradient(sx[:4],sy[:4],mx,my,z[:4],rz,same,valid)
        g=guard_for(mx,mt,task,same)
        changes=(d,g@d)
        immediate=quality(z,sy); inmem=quality(rz,my,valid,immediate)
        lost=sum(s is not None and v.routes.get(k) is None for k,s in m.routes.items() if k!=task)
        idle=sum(s not in v.routes.values() for s in v.live)
        fee=.008*len(v.live)/v.capacity+.002*len(v.cold)+.001*int(new or a.op!="reuse")
        cost=.015*int(new)
        costs.append(cost)
        for b,delta in enumerate(changes):
            after=sx[4:,1]+sx[4:]@(common+l+delta[:8]+delta[8:])
            past=rz+mx@delta[:8]+(mx@delta[8:])*same
            now=quality(after,sy[4:]); all_past=quality(past,my,valid,now)
            retained=quality(past,my,other,now);postacc=accuracy(after,sy[4:])
            retainedacc=masked_acc(past,my,other,postacc)
            worst=min((quality(past,my,mt==k)-quality(old,my,mt==k) for k in tags),default=0.)
            pre_old=quality(rz,my,other,prev)
            shared=sum(v.routes.get(int(k))==a.source for k in tags)
            kept=np.linalg.norm(delta)/max(np.linalg.norm(d),1e-10) if b else 1.
            trial_values[b].append([old_acc,pre_old,now,postacc,retained,retainedacc,retained-prev,
                                   worst,kept,len(tags)/5,shared/5])
            scans[b].append(.30*immediate+.25*now+.45*retained-cost)
            if not b:
                heur=.16*immediate+.34*now+.50*all_past-fee
                # A neutral fixed slot represents blank construction to the historical predictor.
                rows.append([immediate,accuracy(z,sy),now,postacc,inmem,all_past,all_past-inmem,now-immediate,
                             fee,heur,t/12,len(old_routes)/5,(0 if new else old_routes.count(a.source))/5,
                             old_routes.count(a.victim)/5,lost/5,idle/4,len(v.live)/v.capacity,len(v.cold),
                             v.capacity/4,float(task in m.routes),float(not new and a.source==m.routes.get(task)),
                             min(13,t-(-1 if new else m.touched.get(a.source,-1)))/12,
                             min(13,t-m.touched.get(a.victim,-1))/12,float(new),float(not new and a.op=="wake"),
                             0.,float(not new and a.op=="reuse"),float(a.remove=="park"),float(a.remove=="prune"),0.,0.])
        extras.append([float(np.mean(sy*z)),float(np.min(sy*z)),float(np.abs(z-sy).mean())])
    rows=np.asarray(rows); prior=native.acquisition.final.prior.predict(np.column_stack((rows,rows-rows.mean(0))))
    compatible=[i for i in range(n) if regular(m,opts[i]) and rows[i,1]==1.]
    legacy=max(compatible,key=lambda i:(rows[i,0],prior[i])) if compatible else int(prior[:n].argmax())
    err=sorted(1-rows[i,1] for i in range(n) if regular(m,opts[i]))
    gap=err[1]-err[0] if len(err)>1 else 1.
    cells=len(np.unique(observed_cells(sx)))/8
    confidence=np.min(abs(sx[:,1:4]),axis=1).mean()
    plans=[]; xx=[]; legal=[]
    for b in (0,1):
        for i,a in enumerate(opts):
            mean,worst,absolute=extras[i]
            q=[b,prior[i],float(i==legacy and not b),cells,1-rows[i,1],1-cells,mean,worst,prev,
               *trial_values[b][i],float(bool(compatible)),confidence,absolute,gap,costs[i]]
            xx.append(np.r_[rows[i],q]);plans.append(Plan(a,bool(b)))
            legal.append(i<n and (not b or regular(m,a) and other.any()))
    xx=np.asarray(xx);legal=np.asarray(legal)
    return Preview(plans,np.column_stack((xx,xx-xx[legacy])),legal,np.repeat([False,True],4),np.tile(np.arange(4),2),
                   legacy,int(np.argmax(np.where(legal,np.ravel(scans),-np.inf))),np.tile(np.array(costs)>0,2))


def select(m,t,tag,memory,x,y,method,adn):
    fr=preview(m,t,tag,memory,x,y,adn.native)
    base,safe,_=adn.decide(fr.features,fr.protected,fr.legacy,fr.sibling,fr.legal)
    index=safe if method=="risk" else fr.greedy if method=="fixed_trial" else base
    plan=fr.plans[index]
    if method=="single":
        from organism import Action
        plan=Plan(Action("reuse",0))
    return plan


class Body:
    def __init__(self,capacity,kind):
        self.heads=[Organism(capacity,kind) for _ in range(2)]

    def snapshot(self):
        return [m.snapshot() for m in self.heads]

    @classmethod
    def restore(cls,snap):
        body=object.__new__(cls)
        body.heads=[Organism.restore(s) for s in snap]
        return body

    def zero(self):
        for m in self.heads:
            m.common=np.zeros(8)
            m.live={k:np.zeros(8) for k in m.live}
            m.cold={k:np.zeros(8).tobytes() for k in m.cold}

    def prediction(self,tag,x,arity):
        values=np.column_stack([m.predict(tag,x) for m in self.heads])
        return np.argmax(values@CODES[arity].T,axis=1)

    def commit(self,plan,tag,t,mem):
        for m in self.heads:
            if plan.action not in m.actions():raise ValueError("illegal physical action")
            m.apply(plan.action,tag,t);m.check()
        m=self.heads[0];mx,_,mt=mem
        same=np.array([m.routes.get(int(k))==plan.action.source for k in mt])
        g=guard_for(mx,mt,tag,same)
        return g if plan.protect else np.eye(16)

    def update(self,tag,x,y,rx,ry,rt,guard):
        for b,m in enumerate(self.heads):
            key=m.routes[tag];local=m.live[key]
            z=x[:,1]+x@(m.common+local)
            rz=predict_memory(m,rx,rt)
            same=np.array([m.routes.get(int(k))==key for k in rt])
            delta=guard@gradient(x,y[:,b],rx,ry[:,b],z,rz,same,np.ones(len(ry)))
            m.common=m.common+delta[:8];m.live[key]=local+delta[8:]


def body_parameters(body):
    m=body.heads[0]
    return 16*(1+len(m.live)+len(m.cold))
