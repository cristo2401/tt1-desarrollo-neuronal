"""Ablación contrafactual en experiencias privadas de cada organismo."""
from collections import Counter, defaultdict
import numpy as np
from desarrollo85 import Life
from learner71 import COMPASS, distribution

FEATURES = tuple(range(2, 8))
LIMIT = .10


class Experience:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.rows = defaultdict(list)
        self.n = Counter()

    def observe(self, src, tr):
        rows = self.rows[src]
        for i in self.rng.choice(len(tr["action"]),4,replace=False):
            self.n[src] += 1
            slot = len(rows) if len(rows)<128 else int(self.rng.integers(self.n[src]))
            sample = (tr["x"][i].tolist(),int(tr["action"][i]),int(tr["reward"][i]),tuple(tr["signature"]))
            if len(rows)<128:
                rows.append(sample)
            elif slot<128:
                rows[slot]=sample


def risk(rows, common, local, feature, pending=False):
    """Compara el mismo cuerpo con y sin patrón. Devuelve None ante cobertura escasa."""
    if not rows:
        return None
    use = [row for row in rows if row[0][feature] != 0]
    if len(use) < 8:
        return None
    x = np.asarray([r[0] for r in use])
    acts = np.array([r[1] for r in use])
    wins = np.array([r[2]>0 for r in use])
    if wins.sum() < 4:
        return None
    z = x[:,1,None] + x @ (common + local)
    part = x[:,feature,None] * local[feature]
    old = distribution(z+part if pending else z,COMPASS)
    new = distribution(z-part,COMPASS)
    tv = .5*np.abs(old-new).sum(axis=1)
    groups = defaultdict(list)
    for i,row in enumerate(use):
        groups[row[3]].append(i)
    loss = np.maximum(0.,old[np.arange(len(x)),acts]-new[np.arange(len(x)),acts])
    harm = max(float(tv.mean()),float(loss[wins].mean()),*(float(tv[ix].mean()) for ix in groups.values() if len(ix)>=8))
    return dict(harm=harm,n=len(x),positive=int(wins.sum()))


class Patterns(Life):
    def __init__(self,gene,seed,mode,draw_seed):
        super().__init__(gene,"sin_poda",seed)
        self.mode = mode
        self.rng = np.random.default_rng(draw_seed)
        self.memory = Experience(draw_seed)
        self.erased = defaultdict(set)
        self.pending = {}
        self.veto = Counter()

    def observe_trace(self,tr):
        tag=int(tr["tag"][0])
        src=self.m.body.heads[0].routes[tag]
        if self.mode=="atribucion":
            self.memory.observe(src,tr)
        # El optimizador vuelve a aprender desde el valor restante, cero tras borrado.
        count = len(self.erased.pop(src,set()))
        partial = int(self.pending.pop(src,None) is not None)
        return count,partial

    def available(self,src):
        return sorted(set(FEATURES)-self.erased.get(src,set()))

    def measure(self,src,ix,pending):
        common=np.column_stack([h.common for h in self.m.body.heads])
        local=np.column_stack([h.live[src] for h in self.m.body.heads])
        return risk(self.memory.rows[src],common,local,ix,pending)

    def decide(self,src_last):
        age=self.m.age
        idle=sorted((last,src) for src,last in self.last_use.items() if src!=src_last and
                    age-last>=self.expiry+32 and len(self.available(src))>3)
        for _,src in idle:
            if src in self.pending:
                ix=self.pending[src]
                estimate=self.measure(src,ix,True) if self.mode=="atribucion" else None
                passed = self.mode!="atribucion" or (estimate is not None and estimate["harm"]<=LIMIT)
                return ("borra" if passed else "restaura",src,ix,estimate)
            allowed=self.available(src)
            if self.mode!="atribucion":
                return "atenua",src,int(self.rng.choice(allowed)),None
            ranked=[]
            for ix in allowed:
                est=self.measure(src,ix,False)
                if est is not None:
                    ranked.append((est["harm"],ix,est))
            if ranked:
                harm,ix,est=min(ranked)
                if harm<=LIMIT:
                    return "atenua",src,ix,est
            self.veto["riesgo" if ranked else "cobertura"]+=1
        return None

    def matched(self,other):
        if other is None:
            return None
        op,src,_,_=other
        ix=(int(self.rng.choice(self.available(src))) if op=="atenua" else self.pending[src])
        return op,src,ix,None

    def intervene(self,decision):
        if decision is None:
            return
        op,src,ix,_=decision
        if op=="atenua":
            assert src not in self.pending and ix in self.available(src) and len(self.available(src))>3
            self.pending[src]=ix
            factor=.5
        else:
            assert self.pending.pop(src)==ix
            if op=="borra":
                self.erased[src].add(ix)
                factor=0.
            elif op=="restaura":
                factor=2.
            else:
                raise ValueError(op)
        for h in self.m.body.heads:
            h.live[src][ix]*=factor
            h.check()

    def erased_count(self):
        return 2*sum(map(len,self.erased.values()))
