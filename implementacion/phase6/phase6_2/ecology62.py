"""Native TT1 organisms, aligned interfaces, and disjoint developmental and teaching roles."""
from dataclasses import dataclass
import numpy as np
from base62 import rng
from anatomy53 import CODES
from life53 import Learner, Visit, balanced, rules
from lesions import excise, validate_excision
from recover61 import implant
from risk53 import policy
from sensors53 import ARITY, NATIVE
from sensors62 import FAMILIES, bank

TEMPS = (.35,.65,1.,1.5)

def logits(w,x,k):
    return (x[:,1,None]+x@np.asarray(w).T)@CODES[ARITY[k]].T

def probabilities(scores, temp):
    z = scores/temp
    q = np.exp(z-z.max(axis=-1,keepdims=True))
    return q/q.sum(axis=-1,keepdims=True)

def entropy(q):
    return -(q*np.log(np.maximum(q,1e-15))).sum(axis=-1)

def equalized(rows,y,arity):
    g = [rows[y[rows]==c] for c in range(arity)]
    n = min(map(len,g))
    if n<1: raise ValueError("Empty public class")
    return np.concatenate([v[:n] for v in g])

@dataclass
class Domain:
    x: np.ndarray
    soft: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    lx: np.ndarray
    ly: np.ndarray
    lids: np.ndarray
    parts: dict
    signature: np.ndarray

class World:
    def __init__(self,panel,life):
        self.panel, self.life = panel, life
        self.key = 620000+life
        rnd = rng("context",panel,life)
        self.tasks = [2*k+int(rnd.integers(2)) for k in range(4)]
        maps,_ = rules(panel,self.key)
        self.data = {}
        for k,task in enumerate(self.tasks):
            for family in FAMILIES:
                x,soft,labels,ids = bank(panel,life,family,k,"experience")
                lx,_,ly,lids = bank(panel,life,family,k,"lesson")
                assert not np.intersect1d(ids,lids).size
                y = maps[task][labels]
                pieces = {s:[] for s in ("history","qual","match","damage")}
                for c in range(len(NATIVE[k])):
                    p = rng("roles",panel,life,k,c).permutation(np.flatnonzero(labels==c))
                    a,b,d = int(.52*len(p)),int(.68*len(p)),int(.84*len(p))
                    for name,block in zip(pieces,(p[:a],p[a:b],p[b:d],p[d:]),strict=True):
                        pieces[name].extend(block)
                parts = {}
                for name,block in pieces.items():
                    ix=rng("order",panel,life,k,name).permutation(block)
                    parts[name]=ix if name=="history" else equalized(ix,y,ARITY[k])
                assert len(np.unique(np.concatenate(list(parts.values())))) == sum(map(len,parts.values()))
                self.data[family,k]=Domain(x,soft,y,ids,lx,maps[task][ly],lids,parts,soft[parts["history"]].mean(0))
            a,b = (self.data[f,k] for f in FAMILIES)
            assert np.array_equal(a.ids,b.ids) and np.array_equal(a.lids,b.lids)
            assert np.array_equal(a.y,b.y) and np.array_equal(a.ly,b.ly)
    def visit(self,family,k,*key):
        d=self.data[family,k]
        r=rng("visit",self.panel,self.life,k,*key)
        g=d.parts["history"]
        s=r.choice(g,8,replace=False)
        curr=r.choice(g[~np.isin(g,s)],(12,16))
        return Visit(self.tasks[k],k,d.signature,d.x[s],CODES[ARITY[k]][d.y[s]],
                     d.x[curr],CODES[ARITY[k]][d.y[curr]],r.random((12,8)),r.random(192),d.ids[s].tolist())
    def weight(self,m,family,k):
        tag=m.router.resolve(k,self.data[family,k].signature,False)
        return np.asarray(m.readout(tag))
    def world_weights(self,m,family="alumno"):
        return np.stack([self.weight(m,family,k) for k in range(4)])
    def parent(self,cap,family):
        m=Learner("paired",cap)
        order=rng("previous",self.panel,self.life).permutation(4).tolist()
        for tick,k in enumerate(order+order[::-1]):
            m.encounter(self.visit(family,k,"prior",family,tick),tick,"inferred",policy(),False)
        return m.snapshot()
    def pupil(self,k,cap,family,parent=None):
        d=self.data[family,k]
        if parent is None:
            m=Learner("paired",cap)
            eligible=True
            evidence=dict(anchor=None,drop=None,branch=None)
        else:
            m=Learner.restore(parent)
            m.encounter(self.visit(family,k,"return",family),8,"inferred",policy(),False)
            tag=m.router.resolve(k,d.signature,False)
            orig=m.snapshot()
            branch=m.body.heads[0].routes.get(tag)
            if branch is None:
                return None,dict(anchor=None,drop=None,branch=None)
            w=self.weight(m,family,k)
            excise(m,branch)
            validate_excision(orig,m.snapshot(),branch)
            a,b=(d.parts[s] for s in ("qual","damage"))
            anchor=balanced(logits(w,d.x[a],k).argmax(1),d.y[a],ARITY[k])
            drop=balanced(logits(w,d.x[b],k).argmax(1),d.y[b],ARITY[k])-balanced(
                logits(self.weight(m,family,k),d.x[b],k).argmax(1),d.y[b],ARITY[k])
            eligible=anchor+1e-12>=1/ARITY[k]+.10 and drop+1e-12>=.10
            evidence=dict(anchor=anchor,drop=drop,branch=branch)
        tag=m.router.resolve(k,d.signature,True)
        evidence["tag"]=tag
        if parent is None or eligible or family=="externo":
            implant(m,np.zeros((2,8)),tag,1<<tag)
            return m.snapshot(),evidence
        return None,evidence

def mentors(world,k):
    out=[]
    for j,family in enumerate(("alumno","alumno","externo","externo")):
        d=world.data[family,k]
        m=Learner("paired",2)
        other=(k+1+j%2)%4
        for tick,domain in enumerate((other,k,k,k)):
            m.encounter(world.visit(family,domain,"mentor",k,j,tick),tick,"inferred",policy(),False)
        w=world.weight(m,family,k)
        iq,im=d.parts["qual"],d.parts["match"]
        qlog=logits(w,d.x[iq],k)
        mlog=logits(w,d.x[im],k)
        score=balanced(qlog.argmax(1),d.y[iq],ARITY[k])
        grid=[]
        for t in TEMPS:
            probs=probabilities(mlog,t)
            grid.append([float(-np.log(np.maximum(probs[np.arange(len(im)),d.y[im]],1e-15)).mean()),float(entropy(probs).mean())])
        out.append(dict(family=family,id=j,qual=score,match_pred=mlog.argmax(1),grid=grid,
                        lesson_logits=logits(w,d.lx,k),snapshot=m.snapshot()))
    return out

def assign(world,k,cap,status,m,donors):
    d=world.data["alumno",k]
    ix=d.parts["match"]
    scores=logits(world.weight(m,"alumno",k),d.x[ix],k)
    wrong=scores.argmax(1)!=d.y[ix]
    frac=[float((v["match_pred"][wrong]==d.y[ix][wrong]).mean()) if wrong.any() else None for v in donors]
    qualified=[j for j,v in enumerate(donors) if v["qual"]+1e-12>=max(.60,1/ARITY[k]+.15)]
    pairs=[(a,b) for a in qualified for b in qualified if a<2<=b and abs(donors[a]["qual"]-donors[b]["qual"])<=.05+1e-12]
    pair=min(pairs,key=lambda p:(round(abs(donors[p[0]]["qual"]-donors[p[1]]["qual"]),12),
                                 -sum(donors[j]["qual"] for j in p),p)) if pairs else []
    rnd=rng("assigned",world.panel,world.life,k,cap,status)
    rand=int(rnd.choice(pair or qualified)) if qualified else None
    rule=rand
    if pair and wrong.any() and abs(frac[pair[0]]-frac[pair[1]])>1e-12:
        rule=max(pair,key=lambda j:frac[j])
    return dict(random=rand,pair=list(pair),rule=rule,qualified=qualified,complement=frac,
                student_acc=float(1-wrong.mean()),n_errors=int(wrong.sum()),n_match=len(ix),
                n_qual=len(d.parts["qual"]))
