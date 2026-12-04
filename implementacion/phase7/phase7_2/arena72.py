"""A single simultaneous match loop for scripted, frozen and learning players on either seat."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from arena70 import Arena, Layout, Observation
from world71 import PublicReader, Opponent, view_seats
from policies70 import draws
from learner71 import COMPASS, distribution
from base72 import seed


def freeze(model):
    w,p,initial,tags=model.views()
    if not np.array_equal(model.code, COMPASS):
        raise ValueError("decodificador ajeno a la liga")
    return dict(weights=w.tolist(), prototypes=p.tolist(), initial=int(initial), tags=list(map(int,tags)))


class View:
    code=COMPASS

    def __init__(self, policy):
        self.data=policy

    def views(self):
        p=self.data
        return np.array(p["weights"]),np.array(p["prototypes"]),p["initial"],p["tags"]


@dataclass(frozen=True)
class Ticket:
    world:int
    seat:int
    actor:int
    rival:int


@lru_cache(maxsize=8192)
def ticket(panel,league,stream,pair,seat):
    return Ticket(seed(panel,league,"mapa",stream,pair),seat,
                  seed(panel,league,"actor",stream,pair,seat),seed(panel,league,"rival",stream,pair,seat))


def tickets(panel,league,stream,pairs):
    return [ticket(panel,league,stream,p,s) for p in range(pairs) for s in (0,1)]


@lru_cache(maxsize=160)
def terrain_batch(worlds,terrain):
    layout=Layout.seeded(worlds)
    if terrain=="barreras":
        walls=layout.walls.copy()
        walls[:,4,[0,3,5,8]]=True
        layout=Layout(walls,layout.starts,layout.pulses)
    elif terrain!="normal":
        raise ValueError(terrain)
    return layout


def field(batch,terrain):
    worlds, ix=np.unique(np.array([v.world for v in batch],dtype=np.uint64),return_inverse=True)
    base=terrain_batch(tuple(map(int,worlds)),terrain)
    return Arena(base.take(ix))


def subset(obs,ix):
    return Observation(obs.tiles[ix],obs.step,obs.horizon,obs.previous_action[ix],obs.reward[ix])


class Neural:
    def __init__(self, models, keys):
        self.keys=keys
        self.reader=PublicReader(len(keys))
        self.rows=np.arange(len(keys))
        self.slot=np.array([m["initial"] for m in models])
        self.count=np.array([len(m["tags"]) for m in models])
        self.width=int(self.count.max())
        # Padding is never selected by the router. All actors receive only resident branches.
        def fill(name):
            return np.asarray([m[name]+[m[name][0]]*(self.width-n) for m,n in zip(models,self.count,strict=True)])
        self.w,self.proto,self.tags=(fill(k) for k in ("weights","prototypes","tags"))

    def choose(self,obs,record):
        x=self.reader.read(obs)
        if obs.step==7 and self.width>1:
            distance=np.abs(self.reader.signature()[:,None]-self.proto).sum(2)
            distance=np.where(np.arange(self.width)<self.count[:,None],distance,np.inf)
            self.slot=distance.argmin(1)
        z=np.einsum("ni,nij->nj",x,self.w[self.rows,self.slot])+x[:,1,None]
        p=distribution(z,COMPASS)
        a=(draws(self.keys,obs.step)[:,0,None]>=p.cumsum(1)[:,:-1]).sum(1)
        trace=(x,z,p,self.tags[self.rows,self.slot],a) if record else None
        return a, trace


class Side:
    def __init__(self,models,keys,held_factory):
        self.size=len(models)
        scripts=defaultdict(list)
        neural=[]
        for i,model in enumerate(models):
            if isinstance(model,str):
                scripts[model].append(i)
            else:
                neural.append(i)
        self.indices=np.array(neural,dtype=int)
        self.network=Neural([models[i] for i in neural],keys[self.indices]) if neural else None
        self.scripts=[]
        for name,idx in scripts.items():
            ix=np.array(idx)
            if "/" in name:
                if held_factory is None:
                    raise ValueError("rival reservado inaccesible desde la liga")
                op=held_factory(name,keys[ix])
            else:
                op=Opponent(name,keys[ix])
            self.scripts.append((ix,op))
        self.whole_neural=len(neural)==len(models)

    def choose(self,obs,record=False):
        if self.whole_neural:
            return self.network.choose(obs,record)
        if record:
            raise ValueError("se requiere un actor entrenable por trayectoria")
        actions=np.empty(self.size,dtype=np.int8)
        if self.network:
            actions[self.indices]=self.network.choose(subset(obs,self.indices),False)[0]
        for ix,op in self.scripts:
            actions[ix]=op.choose(obs if len(ix)==self.size else subset(obs,ix))
        return actions,None


def play(left,right,batch,*,terrain="normal",record=False,held_factory=None,tape=False):
    if not batch or len(batch)!=len(left) or len(left)!=len(right):
        raise ValueError("lote incompatible")
    arena=field(batch,terrain)
    seats=np.array([v.seat for v in batch])
    rows=np.arange(len(batch))
    actors=Side(left,np.array([v.actor for v in batch],dtype=np.uint64),held_factory)
    rivals=Side(right,np.array([v.rival for v in batch],dtype=np.uint64),held_factory)
    data=[]
    actions=[]
    for _ in range(arena.horizon):
        obs=arena.observe()
        a,trace=actors.choose(view_seats(obs,seats),record)
        b,_=rivals.choose(view_seats(obs,1-seats))
        joint=np.column_stack((np.where(seats,b,a),np.where(seats,a,b)))
        result=arena.step(joint)
        if record:
            data.append((*trace,result.reward[rows,seats]))
        if record or tape:
            actions.append((a+4*b).astype(np.uint8))
    margin=arena.scores[rows,seats]-arena.scores[rows,1-seats]
    if not record:
        return (margin,np.array(actions).T) if tape else margin
    cols=[np.array(v) for v in zip(*data,strict=True)]
    sig=actors.network.reader.signature()
    histories=[]
    for j in rows:
        t={k:col[:,j] for k,col in zip(("x","z","p","tag","action","reward"),cols,strict=True)}
        t["signature"]=sig[j]
        assert t["reward"].sum()==margin[j]
        histories.append(t)
    return margin,np.array(actions).T,histories


def referee(tapes,batch,terrain="normal"):
    arena=field(batch,terrain)
    seats=np.array([v.seat for v in batch])
    rows=np.arange(len(batch))
    tapes=np.asarray(tapes)
    if tapes.shape!=(len(seats),arena.horizon) or (tapes>=16).any():
        raise ValueError("cinta inválida")
    for both in tapes.T:
        a,b=both%4,both//4
        arena.step(np.column_stack((np.where(seats,b,a),np.where(seats,a,b))))
    return arena.scores[rows,seats]-arena.scores[rows,1-seats]
