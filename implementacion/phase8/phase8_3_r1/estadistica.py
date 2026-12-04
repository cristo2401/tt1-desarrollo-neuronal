"""Estimación emparejada con el coste del soporte dentro de las 96 partidas."""
from itertools import product
import numpy as np
from base72 import load_json,sha
from design_r2 import read_group
from diseno81 import commit
from estadistica_r4 import interval
from diseno import ARMS,CUTS,DELAY,METHODS,N,OUT,PHYSICAL,TASKS

METRICS=("llegada","post16","auc96","auc80","terminal","pre16")
CONTRASTS=(("conservar_arena",0,"soporte","encendida",-5,"ni"),
           ("ganar_arena",0,"soporte","apagada",5,"sup"),
           ("recuperar_flechas",1,"soporte","encendida",5,"sup"),
           ("conservar_flechas",1,"soporte","apagada",-5,"ni"),
           ("adulto_joven",1,"adulto","encendida",2,"sup"),
           ("reservorio",1,"adulto","sin_reservorio",2,"sup"),
           ("basal",1,"adulto","sin_basal",2,"sup"))


def compute(raw,alpha,shuffled):
    y=np.asarray([[r["score"] for r in rows] for rows in raw["records"]],dtype=float).T
    assert y.shape==(len(PHYSICAL),len(CUTS))
    avg=y[[PHYSICAL.index("fija0"),PHYSICAL.index("fija1")],:3].mean(0)
    vals=[]
    for name in ARMS:
        delayed=name in (*DELAY,"soporte","intercambio")
        if name in ("soporte","intercambio"):
            choice=alpha if name=="soporte" else shuffled
            name=DELAY[(0.,.5,1.).index(choice)]
        row=y[PHYSICAL.index(name)]
        first=avg if delayed else row[:3]
        post=np.trapezoid(row[2:],CUTS[2:])
        area=(np.trapezoid(first,CUTS[:3])+post)/96
        vals.append([y[0,0] if delayed else row[0],row[2],area,post/80,row[-1],first[-1]])
    return np.array(vals)


def unit(p,m):
    loc=OUT/"vidas"/f"l{p:02d}"/m
    meta=load_json(loc/"resumen.json")
    acc=[]
    alphas=[]
    for row in meta["rows"]:
        prefix=f"s{row['side']}m{row['rep']}"
        values=[]
        choices=row["alphas"]
        for i,task in enumerate(TASKS):
            raw=read_group(loc/(prefix+"_"+task+".json.gz"))
            values.append(compute(raw,choices[i],choices[i^1]))
        acc.append(values)
        alphas.append(choices)
    return np.mean(acc,axis=0),alphas


def estimates(data):
    out={}
    vals=data.mean(1)
    for i,(name,task,left,right,bound,kind) in enumerate(CONTRASTS):
        z=vals[:,task,ARMS.index(left),2]-vals[:,task,ARMS.index(right),2]
        est=interval(z,.05/(4 if i<4 else 3))
        panels=[float(x.mean()) for x in np.array_split(z,2)]
        limit=bound if kind=="ni" else 0.
        passed=est["ci"][0]>limit and min(panels)>limit and (kind=="ni" or est["mean"]>=bound)
        out[name]=dict(**est,panels=panels,values=z.tolist(),kind=kind,margin=bound,passed=bool(passed))
    return out


def analyse(stamp):
    data=[]
    choices=[]
    for p in range(N):
        row=[unit(p,m) for m in METHODS]
        data.append([r[0] for r in row])
        choices.append([r[1] for r in row])
    data=np.asarray(data)
    effects=estimates(data)
    return commit(OUT/"resultados.json",dict(source=stamp,arms=ARMS,metrics=METRICS,tasks=TASKS,methods=METHODS,
                  units=data.tolist(),alphas=choices,effects=effects,
                  passed=all(effects[x[0]]["passed"] for x in CONTRASTS[:4])))
