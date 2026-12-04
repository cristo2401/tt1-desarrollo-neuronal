"""Three passes through a single anatomy, with explicit sensor interfaces and a label-free context router."""
from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter

import numpy as np
from anatomy53 import Body,CODES,body_parameters,padded_memory,select
from common53 import STEPS,rng
from sensors53 import ARITY,DOMAINS,NATIVE,banks
from active_r10 import observed_cells

METHODS=("paired","fixed","fixed_trial","risk","no_replay","single")
VISITS=24
CAPS=(1,2)
MODES=("inferred","known")


def rules(panel,life):
    random=rng("problem",panel,life)
    mapping=[];priors=[]
    for k,native in enumerate(NATIVE):
        n=len(native);a=ARITY[k]
        first=random.permutation(np.arange(n)%a)
        if k==3:first=mapping[0].copy()
        second=random.permutation(first)
        while np.array_equal(second,first):
            second=random.permutation(first)
        order=random.permutation(n)
        freq=np.full(n,.20/(n//2));freq[order[:n//2]]=.80/(n//2)
        mapping.extend((first,second));priors.extend((freq,(2/n)-freq))
    return mapping,priors


def curriculum(panel,life):
    random=rng("order",panel,life)
    groups=[random.permutation(8).tolist() for _ in range(5)]
    return sum(groups[:3],[]),groups[3],groups[4]


def balanced(pred,target,arity):
    return float(np.mean([np.mean(pred[target==c]==c) for c in range(arity)]))


def support_indices(x):
    cells=observed_cells(x)
    counts=np.zeros(8);used=np.zeros(len(x),bool);order=[]
    for _ in range(8):
        i=int(np.argmin(np.where(used,np.inf,counts[cells])))
        used[i]=True;counts[cells[i]]+=1;order.append(i)
    return np.array(order)


class Router:
    def __init__(self):
        self.prototypes={};self.counts={}

    def resolve(self,k,signature,learn):
        keys=[i for i in (2*k,2*k+1) if i in self.prototypes]
        if not keys:
            chosen=2*k
        else:
            distances=[.5*np.abs(self.prototypes[i]-signature).sum() for i in keys]
            chosen=keys[int(np.argmin(distances))]
            if learn and len(keys)==1 and min(distances)>.18:
                chosen=2*k+1
        if learn:
            n=self.counts.get(chosen,0)
            self.prototypes[chosen]=(self.prototypes.get(chosen,signature)*n+signature)/(n+1)
            self.counts[chosen]=n+1
        return chosen

    def snapshot(self):
        return {str(k):[self.counts[k],v.tolist()] for k,v in self.prototypes.items()}

    @classmethod
    def restore(cls,record):
        obj=cls()
        for k,(n,v) in record.items():
            obj.prototypes[int(k)]=np.array(v);obj.counts[int(k)]=n
        return obj


@dataclass
class Visit:
    task:int
    domain:int
    signature:np.ndarray
    support_x:np.ndarray
    support_y:np.ndarray
    current_x:np.ndarray
    current_y:np.ndarray
    replay_draw:np.ndarray
    reservoir_draw:np.ndarray
    evidence_ids:list


def example_roles(bank,panel,life):
    parts={}
    for k,(_,_,y,_) in enumerate(bank):
        for c in range(len(NATIVE[k])):
            ids=rng("roles in life",panel,life,k,c).permutation(np.flatnonzero(y==c))
            a,b=int(.53*len(ids)),int(.70*len(ids))
            for role,group in enumerate((ids[:a],ids[a:b],ids[b:])):
                parts[k,c,role]=group
    return parts


def inputs(bank,parts,panel,life,role,t,task,mapping,probs):
    k=task//2;x,soft,native,ids=bank[k]
    random=rng("visit",panel,life,role,t)
    groups=[parts[k,c,role] for c in range(len(NATIVE[k]))]
    available=np.concatenate(groups)
    p=np.concatenate([np.full(len(g),w/len(g)) for g,w in zip(groups,probs[task],strict=True)])
    pool=random.choice(available,64,replace=False,p=p/p.sum())
    signature=soft[pool].mean(0)
    if role==1:
        return (task,k,signature)
    supp=pool[support_indices(x[pool])]
    assert len(set(ids[supp]))==8
    keep=~np.isin(available,supp)
    current=random.choice(available[keep],12*16,p=p[keep]/p[keep].sum()).reshape(12,16)
    return Visit(task,k,signature,x[supp],CODES[ARITY[k]][mapping[task][native[supp]]],
                 x[current],CODES[ARITY[k]][mapping[task][native[current]]],
                 random.random((12,8)),random.random(12*16),ids[supp].tolist())


def environment(panel,life):
    bank=banks(panel,life,"public")
    parts=example_roles(bank,panel,life)
    mapping,probs=rules(panel,life)
    return tuple([inputs(bank,parts,panel,life,role,t,task,mapping,probs) for t,task in enumerate(seq)]
                 for role,seq in enumerate(curriculum(panel,life)))


class Learner:
    def __init__(self,method,capacity):
        self.method=method
        self.body=Body(capacity,"fixed" if method in ("fixed","fixed_trial","single") else "dynamic")
        self.router=Router()
        self.rows=[];self.total=0

    def snapshot(self):
        return dict(method=self.method,body=self.body.snapshot(),router=self.router.snapshot(),total=self.total,
                    replay=[[x.tolist(),y.tolist(),k] for x,y,k in self.rows])

    @classmethod
    def restore(cls,s):
        self=object.__new__(cls)
        self.method=s["method"];self.body=Body.restore(s["body"]);self.router=Router.restore(s["router"])
        self.total=s["total"];self.rows=[(np.array(x),np.array(y),k) for x,y,k in s["replay"]]
        return self

    def retain(self,visit,tag):
        if self.method=="no_replay":return
        for x,y,u in zip(visit.current_x.reshape(-1,8),visit.current_y.reshape(-1,2),visit.reservoir_draw,strict=True):
            self.total+=1
            i=self.total-1 if self.total<=48 else int(u*self.total)
            if i<48:
                if i==len(self.rows):self.rows.append((x.copy(),y.copy(),tag))
                else:self.rows[i]=(x.copy(),y.copy(),tag)

    def readout(self,tag):
        values=[]
        for m in self.body.heads:
            local=m.weights(m.routes.get(tag))
            values.append((m.common if local is None else m.common+local).tolist())
        return values

    def resolve(self,mode,task,k,signature,learn):
        inferred=self.router.resolve(k,signature,learn)
        return (task if mode=="known" else inferred),inferred

    def encounter(self,visit,t,mode,adn,detail):
        tag,guessed=self.resolve(mode,visit.task,visit.domain,visit.signature,True)
        bit=t%2
        memory=padded_memory(self.rows,bit)
        model=self.body.heads[bit];pre=set(model.touched);before=self.readout(tag)
        plan=select(model,t,tag,memory,visit.support_x,visit.support_y[:,bit],self.method,adn)
        guard=self.body.commit(plan,tag,t,memory)
        after=self.readout(tag);snap={}
        for step in range(12):
            x,y=visit.current_x[step],visit.current_y[step]
            if self.rows:
                drawn=[self.rows[int(u*len(self.rows))] for u in visit.replay_draw[step]]
                rx,ry,rt=(np.asarray(col) for col in zip(*drawn,strict=True))
            else:
                rx,ry,rt=x[:8],y[:8],np.full(8,tag)
            self.body.update(tag,x,y,rx,ry,rt,guard)
            if (detail and step+1 in STEPS) or step==11:
                snap[str(step+1)]=self.readout(tag)
        self.retain(visit,tag)
        m=self.body.heads[0];m.check()
        assert self.body.heads[1].routes==m.routes and self.body.heads[1].touched==m.touched
        return dict(task=visit.task,tag=tag,inferred=guessed,plan=plan.pack(),before=before,arrival=after,
                    steps=snap,parameters=body_parameters(self.body),live=len(m.live),cold=len(m.cold),lost=len(pre-set(m.touched)),
                    replay=len(self.rows),support=visit.evidence_ids)


def follow(env,method,cap,mode,adn):
    start=perf_counter()
    initial,frozen,repeat=env
    m=Learner(method,cap)
    learned=[m.encounter(v,t,mode,adn,False) for t,v in enumerate(initial)]
    checkpoint=m.snapshot()
    infer=[]
    for task,k,sig in frozen:
        tag,guess=m.resolve(mode,task,k,sig,False)
        infer.append(dict(task=task,tag=tag,inferred=guess,weights=m.readout(tag)))
    assert m.snapshot()==checkpoint
    restore=Learner.restore(checkpoint)
    restore.body.zero()
    fresh=Learner(method,cap)
    recovery={}
    for key,learner,offset in (("continued",m,len(initial)),("zeroed",restore,len(initial)),("scratch",fresh,0)):
        recovery[key]=[learner.encounter(v,offset+t,mode,adn,True) for t,v in enumerate(repeat)]
    return dict(learning=learned,inference=infer,recovery=recovery,checkpoint=checkpoint,final=m.snapshot(),
                seconds=perf_counter()-start)


def judge_targets(panel,life):
    native=banks(panel,life,"judges");mapping,_=rules(panel,life)
    return [(native[t//2][0],mapping[t][native[t//2][2]],ARITY[t//2],
             mapping[t][native[t//2][1].argmax(1)]) for t in range(8)]


def evaluate_weights(w,x,labels,arity):
    pred=(x[:,1,None]+x@np.asarray(w).T)@CODES[arity].T
    return balanced(pred.argmax(1),labels,arity)
