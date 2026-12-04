"""Resident linear residuals over a primitive basis, with a physically separate cold copy."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Action:
    op: str
    source: int = -1
    victim: int = -1
    remove: str = "none"


class Organism:
    def __init__(self, capacity, kind):
        if capacity not in (1,2,4) or kind not in ("dynamic","noarchive","fixed","shared"):
            raise ValueError((capacity,kind))
        self.capacity, self.kind = capacity, kind
        self.common = np.zeros(8)
        self.live, self.cold, self.routes, self.touched = {}, {}, {}, {}
        self.serial = 0
        if kind=="fixed":
            for i in range(capacity+1):
                if i==capacity:
                    self.cold[i] = np.zeros(8).tobytes()
                else:
                    self.live[i] = np.zeros(8)
                self.touched[i] = -1
            self.serial = capacity+1

    def clone(self):
        # Training replaces arrays. Cold bytes are immutable. No twin is mutated in place.
        other = object.__new__(Organism)
        other.capacity,other.kind,other.serial = self.capacity,self.kind,self.serial
        other.common = self.common
        for k in ("live","cold","routes","touched"):
            setattr(other,k,getattr(self,k).copy())
        return other

    def check(self):
        keys = set(self.live)|set(self.cold)
        assert not self.live.keys() & self.cold.keys()
        assert len(self.live)<=self.capacity and len(self.cold)<=int(self.kind not in ("shared","noarchive"))
        assert set(self.touched)==keys and all(s is None or s in keys for s in self.routes.values())
        if self.kind=="fixed":
            assert len(keys)==self.capacity+1 and len(self.live)==self.capacity
        assert all(a.shape==(8,) and np.isfinite(a).all() for a in (self.common,*self.live.values()))
        assert all(len(v)==64 and np.isfinite(np.frombuffer(v,dtype=np.float64)).all() for v in self.cold.values())

    def snapshot(self):
        return dict(capacity=self.capacity,kind=self.kind,serial=self.serial,common=self.common.tolist(),
                    live={str(s):w.tolist() for s,w in self.live.items()},
                    cold={str(s):b.hex() for s,b in self.cold.items()},
                    routes={str(t):s for t,s in self.routes.items()},
                    touched={str(s):t for s,t in self.touched.items()})

    @classmethod
    def restore(cls,obj):
        self=cls(obj["capacity"],obj["kind"])
        self.serial=obj["serial"]
        self.common=np.array(obj["common"])
        self.live={int(s):np.array(w) for s,w in obj["live"].items()}
        self.cold={int(s):bytes.fromhex(b) for s,b in obj["cold"].items()}
        self.routes={int(t):s for t,s in obj["routes"].items()}
        self.touched={int(s):t for s,t in obj["touched"].items()}
        self.check()
        return self

    def weights(self,s,*,cold=True):
        if s in self.live:
            return self.live[s]
        if cold and s in self.cold:
            return np.frombuffer(self.cold[s], dtype=np.float64)
        return None

    def predict(self,task,x,*,cold=True):
        loc=self.weights(self.routes.get(task),cold=cold)
        return x[:,1]+x@(self.common if loc is None else self.common+loc)

    def predict_tags(self,tags,x):
        z=x[:,1]+x@self.common
        for t in np.unique(tags):
            loc=self.weights(self.routes.get(int(t)))
            if loc is not None:
                mask=tags==t
                z[mask]+=x[mask]@loc
        return z

    def _unlink(self,s):
        for task,branch in self.routes.items():
            if branch==s:
                self.routes[task]=None

    def actions(self):
        if self.kind=="shared":
            return [Action("shared")]
        candidates=[]
        for s in sorted(self.live):
            candidates.append(Action("reuse",s))
            if self.kind=="fixed":
                candidates.append(Action("reset",s))
            else:
                for v in sorted(self.live.keys()-{s}):
                    candidates.append(Action("reuse",s,v,"prune"))
                    if self.kind=="dynamic":
                        candidates.append(Action("reuse",s,v,"park"))
        sources=[("wake",s) for s in self.cold]
        if self.kind=="fixed":
            sources.extend(("wake_reset",s) for s in self.cold)
        else:
            sources.append(("grow",self.serial))
        for op,s in sources:
            if len(self.live)<self.capacity:
                candidates.append(Action(op,s))
            else:
                for v in sorted(self.live):
                    if self.kind!="fixed":
                        candidates.append(Action(op,s,v,"prune"))
                    if self.kind!="noarchive":
                        candidates.append(Action(op,s,v,"park"))
        return candidates

    def apply(self,a,task,t):
        """Commit a legal candidate. Callers enumerate from the current checkpoint."""
        if a.op=="shared":
            self.routes[task]=None
            return
        restored=None
        if a.op in ("wake","wake_reset"):
            restored=np.frombuffer(self.cold.pop(a.source),dtype=np.float64).copy()
        if a.victim>=0:
            removed=self.live.pop(a.victim)
            if a.remove=="park":
                if self.cold:
                    lost=next(iter(self.cold))
                    del self.cold[lost], self.touched[lost]
                    self._unlink(lost)
                self.cold[a.victim]=removed.tobytes()
            elif a.remove=="prune":
                del self.touched[a.victim]
                self._unlink(a.victim)
            else:
                raise ValueError(a)
        if a.op=="grow":
            assert a.source==self.serial
            self.live[a.source]=np.zeros(8)
            self.serial+=1
        elif a.op in ("reset","wake_reset"):
            self._unlink(a.source)
            self.live[a.source]=np.zeros(8)
        elif a.op=="wake":
            self.live[a.source]=restored
        elif a.op!="reuse":
            raise ValueError(a.op)
        self.routes[task]=a.source
        self.touched[a.source]=t

    def update(self,task,x,y,rx,ry,tags):
        """One mean-square gradient step. Every sample updates the common coefficients."""
        grad=(self.predict(task,x)-y)@x
        residual=self.predict_tags(tags,rx)-ry
        total=len(y)+len(ry)
        self.common=self.common-.09*(grad+residual@rx)/total
        s=self.routes.get(task)
        if s is not None:
            assert s in self.live
            mask=np.array([self.routes.get(int(t))==s for t in tags],dtype=bool)
            self.live[s]=self.live[s]-.36*(grad+residual[mask]@rx[mask])/total


def fit_visit(m,e,*,steps=None,first=0):
    if steps is None:
        steps=len(e.current_y)-first
    for j in range(first,first+steps):
        m.update(e.task,e.current_x[j],e.current_y[j],e.replay_x[j],e.replay_y[j],e.replay_tags[j])


def accuracy(z,y):
    return float(np.mean((z>0)==(y>0)))


def grade(m,panels,tasks,*,cold=True):
    return {int(t):accuracy(m.predict(t,panels[t][0],cold=cold),panels[t][1]) for t in tasks}
