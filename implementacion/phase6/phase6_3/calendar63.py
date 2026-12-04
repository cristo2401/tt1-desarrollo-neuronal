"""Consultation masks, paired class quotas and physical anatomy diagnostics."""
import numpy as np
from anatomy53 import body_parameters
from sensors53 import ARITY
from ecology62 import probabilities

ARMS=("constante","gradual","repartido","intermitente","tardio","autonomo","aleatorio")
TYPES=("nuevo","lesionado")
TEMP=.65

def mask(arm,spec):
    if arm=="intermitente":
        n=[2 if t%2==spec["pulse"] else 0 for t in range(6)]
    else:
        n={"constante":(2,)*6,"gradual":(2,2,1,0,1,0),"repartido":(1,)*6,
           "tardio":(0,1,0,1,2,2),"autonomo":(0,)*6,"aleatorio":(0,)*6}[arm]
    a=np.zeros((6,2),bool)
    for t,v in enumerate(n):
        if v==2: a[t]=True
        if v==1: a[t,spec["rails"][t]]=True
    return a

def choose(y,score):
    assigned=np.arange(8)
    for label in np.unique(y[:8]):
        slots=np.flatnonzero(y[:8]==label)
        candidates=np.flatnonzero(y==label)
        assigned[slots]=candidates[np.argsort(-score[candidates],kind="stable")[:len(slots)]]
    return assigned

def correct_confidence(logits,y):
    return probabilities(logits,TEMP)[np.arange(len(y)),y]

def anatomy(m,tag):
    head=m.body.heads[0]
    return dict(route=head.routes.get(tag),routes={str(k):v for k,v in head.routes.items()},
                active=16*(1+len(head.live)),total=body_parameters(m.body),
                resident=len(head.live),archived=len(head.cold),serial=head.serial)

def event_record(event,m,target_tag):
    return dict(tag=event["tag"],plan=event["plan"],**anatomy(m,target_tag))
