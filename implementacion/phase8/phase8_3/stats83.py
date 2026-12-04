"""Primero se resumen las vidas hermanas y después se compara cada réplica independiente."""
import numpy as np
from base72 import load_json,sha
from design82 import CUTS,FIELDS,SIZE
from design_r2 import read_group
from design83 import METHODS,MUTANTS,N,OUT
from diseno81 import commit
from estadistica_r4 import interval
from canales83 import TASKS

FACTORS=("00","10","01","11")
EVO=("viabilidad","ganancia","diversidad","rutas","ganancia_cruzada","area_base","retencion_base")
PRIMARY=("ventaja_cohorte","aporte_tasa","aporte_margen","viabilidad","ganancia","diversidad",
         "seleccion_familiar","seleccion_flechas","soma_flechas")


def genetic_unit(p,m):
    folder=OUT/"vidas"/f"l{p:02d}"/m
    sums=load_json(folder/"resumen.json")
    ids=load_json(folder/"indices.json")
    assert ids["source"]==sha(folder/"resumen.json")
    values=np.array([row["metrics"] for row in sums["rows"]])
    offset=0
    factor=[]
    evolution=[]
    for s in (0,1):
        index=ids["indices"][s]
        size=len(sums["units"][s*4]["genes"])
        block=values[offset:offset+4*size].reshape(4,size,len(FIELDS))
        offset+=4*size
        factor.append(np.stack([block[:,[index[f"f/{j}/{f}"] for j in range(SIZE)]].mean((0,1)) for f in FACTORS]))
        for j in ids["ancestry"][s]:
            pair=[]
            for epoch in ("G0","G3"):
                prefix=f"v/{j}/{epoch}"
                base=block[:,index[prefix+"/base"]]
                mutants=block[:,[index[f"{prefix}/{k}"] for k in range(MUTANTS)]]
                avg=mutants.mean(0)
                viable=(avg[:,0]>=55)&(avg[:,5]>=50)
                delta=mutants[:,:,0]-base[:,0,None]
                a,b=delta[:2].mean(0),delta[2:].mean(0)
                cross=.5*(np.where(a>0,b,0)+np.where(b>0,a,0)).mean()
                tv,route=np.mean([row["values"][f"{j}/{epoch}"] for row in ids["probes"][s*4:s*4+4]],0)
                pair.append([100*viable.mean(),np.maximum(0,delta.mean(0)).mean(),tv,route,
                             cross,base[:,0].mean(),base[:,5].mean()])
            evolution.append(pair)
    assert offset==len(values)
    return np.mean(factor,0),np.mean(evolution,0)


def transmission_unit(p,m):
    folder=OUT/"canales"/f"l{p:02d}"/m
    sides=[]
    for s in (0,1):
        tasks=[]
        for task in TASKS:
            raw=read_group(folder/f"s{s}_{task}.json.gz")
            ys=np.array([[r["score"] for r in records] for records in raw["records"]]).T
            tasks.append(np.column_stack((ys[:,0],np.trapezoid(ys,CUTS,axis=1)/96,ys[:,-1])))
        sides.append(tasks)
    return np.mean(sides,0)


def contribution(f):
    z,r,m,both=np.moveaxis(f,-1,0)
    return np.stack((both-z,.5*(r-z+both-m),.5*(m-z+both-r),both-r-m+z),axis=-1)


def contrast(x,threshold):
    est=interval(x,.05/3)
    panels=[float(v.mean()) for v in np.array_split(x,2)]
    return dict(**est,panels=panels,positive=int((x>0).sum()),values=x.tolist(),threshold=threshold,
                passed=bool(est["ci"][0]>0 and est["mean"]>=threshold and min(panels)>0))


def analyse(stamp):
    f,e,c=[],[],[]
    for p in range(N):
        g=[genetic_unit(p,m) for m in METHODS]
        f.append([pair[0] for pair in g])
        e.append([pair[1] for pair in g])
        c.append([transmission_unit(p,m) for m in METHODS])
    f,e,c=map(np.asarray,(f,e,c))
    con=contribution(f[:,:,:,0])
    np.testing.assert_allclose(con[:,:,0],con[:,:,1]+con[:,:,2],atol=1e-10)
    assert np.allclose(f[:,:,0],f[:,[0],0])
    gene=con[:,1]-con[:,0]
    delta=e[:,0,1]-e[:,0,0]
    channels=c.mean(1)[:,:,:,1]
    contrasts=[*gene[:,:3].T,*delta[:,:3].T,channels[:,0,2]-channels[:,0,3],channels[:,1,2]-channels[:,1,3],channels[:,1,1]-channels[:,1,0]]
    primary={name:contrast(v,limit) for name,v,limit in zip(PRIMARY,contrasts,[1]*3+[0]*3+[2]*3,strict=True)}
    return commit(OUT/"resultados.json",dict(registry=stamp,methods=METHODS,factors=FACTORS,metrics=FIELDS,evo_metrics=EVO,
                  genetic=f.tolist(),evolvability=e.tolist(),channels=c.tolist(),primary=primary,
                  evolvability_pass=all(primary[k]["passed"] for k in PRIMARY[3:6])))
