"""Bounded sensory records and a genuine two-head swap. No task labels or examiner inputs."""
from dataclasses import dataclass
import math
import numpy as np
from organism import Action
from player_r2 import execute,layout

def visible_cue(x):
    axis,third=float(x[6]),float(x[7])
    return ((1.-third+axis)/2,(1.-third-axis)/2,third,0.)

def distance(a,b):
    return sum(abs(x-y) for x,y in zip(a,b,strict=True))*.5

class Cards:
    """Two public cue records per physically existing source, in both players and controls."""
    def __init__(self,record=None):
        self.rows={} if record is None else {int(s):[r.copy() for r in rs] for s,rs in record["rows"].items()}
        self.last=None if record is None or record["last"] is None else tuple(record["last"])

    def snapshot(self):
        return dict(rows={str(k):v for k,v in self.rows.items()},last=self.last)

    def learn(self,m,trace):
        cue=visible_cue(trace["x"][0])
        src=m.body.heads[0].routes[int(trace["tag"][0])]
        rows=self.rows.setdefault(src,[])
        row=next((r for r in rows if tuple(r["cue"])==cue),None)
        if row is None:
            if len(rows)==2:
                rows.remove(min(rows,key=lambda r:(r["n"],r["last"])))
            row=dict(cue=list(cue),n=0,last=0,confidence=0.,positive=0.,negative=0.)
            rows.append(row)
        decay=.20 if row["n"] else 1.
        row["n"]+=1
        row["last"]=m.age+1
        reward=trace["reward"]
        for k,val in (("confidence",trace["p"].max(1).mean()),("positive",(reward>0).mean()),("negative",(reward<0).mean())):
            row[k]+=(float(val)-row[k])*decay
        self.last=cue

    def clean(self,m):
        h=m.body.heads[0]
        self.rows={s:v for s,v in self.rows.items() if s in h.live or s in h.cold}

    def describe(self,source,cue,age):
        rows=self.rows.get(source,[])
        if not rows:
            return [1.,0.,0.,0.,0.,0.,0.]
        row=min(rows,key=lambda r:(distance(r["cue"],cue),-r["n"]))
        other=max((r["n"] for r in rows if tuple(r["cue"])!=cue),default=0)
        return [distance(row["cue"],cue),math.log1p(row["n"]),row["confidence"],row["positive"],
                row["negative"],math.log1p(age-row["last"]),math.log1p(other)]

@dataclass(frozen=True)
class Option:
    kind:str
    source:int=-1
    victim:int=-1
    slot:int=-1

    def record(self):
        return [self.kind,self.source,self.victim,self.slot]

def serving(m,cue):
    h=m.body.heads[0]
    tags=[tag for tag in sorted(m.router.prototypes) if h.routes.get(tag) in h.live]
    tag=min(tags,key=lambda t:distance(m.router.prototypes[t],cue)) if tags else m.tag
    return tag,h.routes[tag]

def docking_slot(m,victim,cue):
    h=m.body.heads[0]
    owned=[k for k in sorted(m.router.prototypes) if h.routes.get(k)==victim]
    if owned:
        return min(owned,key=lambda t:distance(m.router.prototypes[t],cue))
    for tag in (0,1):
        if h.routes.get(tag) not in h.live:
            return tag
    # Both old tags may alias a single surviving source. Leave its other route intact.
    return serving(m,cue)[0]

def options(m,cue,legacy,review):
    h=m.body.heads[0]
    choices=[Option("reusar")]
    if legacy!="reusar":
        a,_=layout(m,review)
        choices.append(Option(legacy,a.source,a.victim,review[1]))
    if h.cold:
        cold=next(iter(h.cold))
        for action in h.actions():
            if action.op=="wake" and action.source==cold and (action.victim<0 or action.remove=="park"):
                choices.append(Option("reactivar",cold,action.victim,docking_slot(m,action.victim,cue)))
    return choices

def apply(m,cue,op,trace=None,review=None):
    if op.kind=="reusar":
        return
    if op.kind!="reactivar":
        execute(m,trace,review,op.kind)
        return
    action=Action("wake",op.source,op.victim,"park" if op.victim>=0 else "none")
    if any(action not in h.actions() for h in m.body.heads):
        raise ValueError("intercambio físico inviable")
    for h in m.body.heads:
        h.apply(action,op.slot,m.age//4)
        h.check()
    m.router.prototypes[op.slot]=np.asarray(cue,dtype=float).copy()
    m.router.counts[op.slot]=1
    m.tag,m.guard_source,m.guard=op.slot,op.source,np.eye(16)

CARD_FIELDS=("distancia","log_exposiciones","confianza","recompensa_positiva","recompensa_negativa",
             "log_tiempo","log_otro_contexto")
FEATURES=("al_ver_senal","reactiva","explora","copia","victima_responde","victima_tiene_ruta",
          "distancia_ruta","distancia_sobreviviente","colision_de_senal",
          *(obj+"_"+f for obj in ("actual","archivo","victima","sobreviviente") for f in CARD_FIELDS))

def features(m,cards,cue,op,arrival):
    h=m.body.heads[0]
    tag,src=serving(m,cue)
    cold=next(iter(h.cold),-1)
    other=next((k for k in sorted(h.live) if k!=op.victim and k!=src),None)
    if other is None:
        other=next((k for k in sorted(h.live) if k!=op.victim),-1)
    surviving_tags=[t for t,p in m.router.prototypes.items() if h.routes.get(t)==other and t!=op.slot]
    d=min((distance(m.router.prototypes[t],cue) for t in surviving_tags),default=1.)
    x=[float(arrival),float(op.kind=="reactivar"),float(op.kind=="explorar"),float(op.kind=="copia"),
       float(op.victim==src),float(op.victim in h.routes.values()),distance(m.router.prototypes.get(tag,(0,0,0,0)),cue),
       d,float(d==0)]
    for s in (src,cold,op.victim,other):
        x.extend(cards.describe(s,cue,m.age))
    return x
