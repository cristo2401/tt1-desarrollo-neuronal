"""Comparaciones por tarea y genealogía, con todos los sondeos en el denominador."""
from itertools import product

import numpy as np
from analisis_progreso import curves
from design_r2 import read_group
from diseno81 import commit
from stats_short import effect
from diseno_ocho import ARMS,CUTS,METRICS,METHODS,N,OUT,TASKS,advantage

PRIMARY=(("convergentes_r2",6,"r2","sup"),("tres_r2",7,"r2","sup"),
         ("convergentes_apagada",6,"apagada","ni"),("tres_apagada",7,"apagada","ni"),
         ("rotadas_apagada",1,"apagada","ni"),("arena_encendida",0,"encendida","ni"))
SECONDARY=tuple((f"{TASKS[t]}_{ref}",t,ref,"sup") for ref in ("inicial8","posterior8") for t in (6,7))
INDEX={0:{0:0,1:1},4:{0:2,.5:3,1:4},8:{0:5,1:6},16:{0:7,1:8}}
MIX={4:(2,4),8:(5,6),16:(7,8)}
READINGS=("online","held","frozen","reread","diagnostic")


def segments(y,delay,weight):
    selected=y[INDEX[delay][weight]]
    mixed=y[list(MIX[delay])].mean(0) if delay else selected
    return mixed,selected


def measure(y,delay,weight):
    i=CUTS.index(delay)
    mix,sel=segments(y,delay,weight)
    total=np.trapezoid(mix[:i+1],CUTS[:i+1])+np.trapezoid(sel[i:],CUTS[i:])
    j=CUTS.index(16)
    return [total/96,sel[-1],np.trapezoid(sel[j:],CUTS[j:])/80]


def analyse(stamp):
    values,details=[],[]
    for p in range(N):
        regimes,p_detail=[],[]
        for m in METHODS:
            folder=OUT/"vidas"/f"l{p:02d}"/m
            scores,regime_detail=[],[]
            for side,rep in product(range(2),range(4)):
                world,world_detail=[],[]
                for t in TASKS:
                    raw=read_group(folder/f"s{side}m{rep}_{t}.json.gz")
                    y=curves(raw)
                    choices=[raw["decisions"][a] for a in ARMS]
                    metrics=[measure(y,*decision) for decision in choices]
                    world.append(metrics)
                    world_detail.append(dict(decisions=choices,areas=[z[0] for z in metrics],
                                             returns=[advantage(raw[r]["scores"]) for r in READINGS]))
                scores.append(world)
                regime_detail.append(world_detail)
            regimes.append(np.mean(scores,axis=0))
            p_detail.append(regime_detail)
        values.append(regimes)
        details.append(p_detail)
    units=np.asarray(values)
    x=units.mean(1)[:,:,:,0]
    effects={}
    for family in (PRIMARY,SECONDARY):
        for name,task,ref,kind in family:
            delta=x[:,task,0]-x[:,task,ARMS.index(ref)]
            effects[name]=effect(delta,len(family),kind,-5 if kind=="ni" else 2)
    passed=all(effects[k]["passed"] for k,_,_,_ in PRIMARY)
    commit(OUT/"resultados.json",dict(source=stamp,units=units.tolist(),detail=details,arms=ARMS,
           tasks=TASKS,methods=METHODS,readings=READINGS,metrics=METRICS,effects=effects,passed=passed,
           selected="r4" if passed else "r2"))
