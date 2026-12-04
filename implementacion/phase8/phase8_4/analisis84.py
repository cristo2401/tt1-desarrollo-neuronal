"""Tiempo restringido, inferencia emparejada y decisiones H7/H8/G5 separadas."""
from itertools import product
import numpy as np
from scipy.stats import t
from base72 import load_json,sha
from design_r2 import read_group
from diseno81 import commit
from diseno84 import CUTS,OLD82,OUT,TAGS


def estimate(x,alpha=.05):
    v=np.asarray(x,dtype=float)
    mean=v.mean()
    half=t.isf(alpha/2,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return dict(mean=float(mean),ci=[float(mean-half),float(mean+half)],values=v.tolist())


def criterion(scores,target=60,horizon=96):
    y=np.asarray(scores)
    if y[0]>=target:
        return 0,True
    ids=np.flatnonzero((y[1:]>=target)&(y[:-1]>=target))
    return (4*(int(ids[0])+1),True) if len(ids) else (horizon,False)


def metrics(margins):
    # corte × hijo × 32 episodios. Se observan ambos asientos de cada mapa.
    utility=50*(np.sign(np.asarray(margins))+1)
    scores=utility.mean(2)
    time,hit=np.array([criterion(y) for y in scores.T]).T
    return np.column_stack((time,100*hit,scores[0],np.trapezoid(scores,CUTS,axis=0)/96,scores[-1])),scores


def signflip(z):
    z=np.asarray(z)
    signed=np.array(list(product((-1,1),repeat=len(z))))@z/len(z)
    return float((np.abs(signed)>=abs(z.mean())-1e-12).mean())


def analyse(stamp):
    results=[]; curves=[]; memories=[]; opponents=[]
    for p in range(16):
        sides=[]; cc=[]; mm=[]; oo=[]
        for side in (0,1):
            f=OUT/"vidas"/f"l{p:02d}"/f"lado{side}"
            summary=load_json(f/"resumen.json")
            assert summary["source"]==stamp
            names=np.array(summary["arms"])
            tests=[s["margins"] for j in range(4) for s in read_group(f/f"b{j}.json.gz")["reads"]]
            v,y=metrics(tests)
            sides.append([v[names==a].mean(0) for a in TAGS])
            cc.append([y[:,names==a].mean(1) for a in TAGS])
            final=(np.sign(np.array(tests[-1]))+1)*50
            # Cada bloque de cuatro mapas representa los cuatro rivales, con dos asientos.
            oo.append([final[names==a].reshape(-1,4,4,2).mean((0,1,3)) for a in TAGS])
            pre,post=np.array(summary["pre"]),np.array(summary["post"])
            recover=np.array(summary["return_a"])
            mm.append([dict(pre=pre[:,j].tolist(),post=post[:,j].tolist(),
                            change=float((post-pre)[:,j].mean()),recovery=criterion(recover[:,j],pre[0,j]-5,24))
                       for j in (0,1)])
        results.append(np.mean(sides,0)); curves.append(np.mean(cc,0)); memories.append(mm); opponents.append(np.mean(oo,0))
    u=np.array(results)
    diff=u[:,1]-u[:,0]
    saving=-diff[:,0]
    panels=[estimate(z) for z in np.array_split(saving,2)]
    loss=np.array([[np.mean([v[j]["change"] for v in pair]) for j in (0,1)] for pair in memories])
    guard={k:estimate(z,.05/3) for k,z in (("natal",diff[:,2]),("area",diff[:,3]),("retencion",loss[:,1]-loss[:,0]))}
    h7=bool(saving.mean()>=4 and all(v["ci"][0]>0 for v in panels) and all(v["ci"][0]>-5 for v in guard.values()))
    eco=load_json(OLD82/"resultados.json")["eco"]
    transfer=estimate(u[:,TAGS.index("liga"),3]-u[:,TAGS.index("reciente"),3],.1)
    h8=bool(eco["specialization"]["passed"] and transfer["ci"][0]>-2)
    specificity=load_json(OUT/"juez.json")
    public_gate=bool(min(eco["controls"])>=15)
    valid=bool(specificity["official_complete"] and specificity["distinct_rule"] and specificity["distinct_demand"])
    commit(OUT/"resultados.json",dict(source=stamp,tags=TAGS,fields=["tiempo","alcanza","natal","area","final"],
           units=u.tolist(),curves=np.array(curves).tolist(),opponents=np.array(opponents).tolist(),memory=memories,
           saving=estimate(saving),panels=panels,sensitivity=signflip(saving),guards=guard,
           h7_numeric=h7,h7_supported=h7 and valid,h8_public=eco["specialization"],h8_transfer=transfer,
           h8_supported=h8 and valid,league_sensitivity=eco["controls"],public_gate=public_gate,
           heldout_valid=valid,g5=valid and public_gate))
