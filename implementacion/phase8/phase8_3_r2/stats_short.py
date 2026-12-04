"""Estimación emparejada, corte de activación discontinuo y descomposición de la ganancia."""
import numpy as np
from base72 import load_json
from design_r2 import read_group
from diseno81 import commit
from estadistica_r4 import interval
from design_short import ADULT,ALPHAS,ARMS,CUTS,DELAYS,METRICS,METHODS,N,OUT,TASKS

PRIMARY=(("recupera_arena",0,"corto","largo","sup",2),("recupera_rotadas",1,"corto","largo","sup",2),
         ("conserva_arena",0,"corto","on","ni",-5),("conserva_rotadas",1,"corto","off","ni",-5))
MID=tuple((f"{TASKS[t]}_{endpoint}",t,"c05",endpoint,"sup",1) for t in (2,3) for endpoint in ("c0","c1"))


def specs(short,long):
    return ((4,short),(16,long),(16,short),(4,float(short>0)),*((d,a) for d in DELAYS for a in ALPHAS))


def measures(y,mix,delay):
    cut=CUTS.index(delay)
    full=(np.trapezoid(mix[:cut+1],CUTS[:cut+1])+np.trapezoid(y[cut:],CUTS[cut:]))/96
    return [full,y[-1],np.trapezoid(y[3:],CUTS[3:])/80,mix[1] if delay>4 else y[1],y[3]]


def read_values(raw,choices):
    ys=np.asarray([[r["score"] for r in rows] for rows in raw["records"]]).T
    mix=ys[[6,8]].mean(0)  # ambos extremos tardíos siguen congelados hasta el corte de 16
    vals=[measures(ys[3*DELAYS.index(d)+ALPHAS.index(a)],mix,d) for d,a in specs(*choices)]
    mech=[measures(y,mix,0) for y in ys[9:]]
    return vals,mech


def lot(p,m):
    folder=OUT/"vidas"/f"l{p:02d}"/m
    summary=load_json(folder/"resumen.json")
    units,adults,alphas=[],[],[]
    for row in summary["rows"]:
        arms=[]
        for i,t in enumerate(TASKS):
            raw=read_group(folder/f"s{row['side']}m{row['rep']}_{t}.json.gz")
            v,a=read_values(raw,row["choices"][i])
            arms.append(v)
            if t=="rotadas":
                adults.append(a)
        units.append(arms)
        alphas.append(row["choices"])
    return np.mean(units,0),np.mean(adults,0),alphas


def effect(z,n_tests,kind,cutoff):
    z=np.asarray(z)
    result=interval(z,.05/n_tests)
    panels=[float(a.mean()) for a in np.array_split(z,2)]
    bound=cutoff if kind=="ni" else 0.
    passed=(None if kind=="interaccion" else bool(result["ci"][0]>bound and min(panels)>bound
                                                   and (kind=="ni" or result["mean"]>=cutoff)))
    return dict(**result,panels=panels,values=z.tolist(),kind=kind,bound=cutoff,passed=passed)


def analyse(stamp):
    units,mechanism,alphas=[],[],[]
    for p in range(N):
        groups=[lot(p,m) for m in METHODS]
        units.append([g[0] for g in groups])
        mechanism.append([g[1] for g in groups])
        alphas.append([g[2] for g in groups])
    x=np.asarray(units).mean(1)[:,:,:,0]
    effects={}
    for pool in (PRIMARY,MID):
        for name,t,left,right,kind,bound in pool:
            z=x[:,t,ARMS.index(left)]-x[:,t,ARMS.index(right)]
            effects[name]=effect(z,len(pool),kind,bound)
    adult,unified,school,both=np.asarray(mechanism).mean(1)[:,:,0].T
    for name,z in (("calendario",adult-school),("rutas",adult-unified),("interaccion",adult-school-unified+both)):
        effects[name]=effect(z,3,"interaccion" if name=="interaccion" else "sup",2)
    return commit(OUT/"resultados.json",dict(source=stamp,arms=ARMS,tasks=TASKS,methods=METHODS,
                  metrics=METRICS,adult_arms=ADULT,units=np.asarray(units).tolist(),adult=np.asarray(mechanism).tolist(),alphas=alphas,effects=effects,
                  passed=all(effects[v[0]]["passed"] for v in PRIMARY)))
