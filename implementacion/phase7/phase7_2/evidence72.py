"""Per-league secondary endpoints and descriptive, league-clustered effects for witnessed operations."""
import numpy as np
from base72 import ARMS,OUT,unit,boot,ci,score,load_json


def secondary(panel,n):
    rows=[]
    events=[]
    for i in range(n):
        raw=load_json(unit(panel,i)/"extension.json")
        measures={}
        for arm,x in raw["transfer"].items():
            by_t={}
            for k,margins in x["B"].items():
                by_t[int(k)]=float(np.mean([score(v) for v in margins]))
                measures[f"{arm}/B{k}"]=by_t[int(k)]
            measures[arm+"/ganancia"]=float(np.trapezoid([by_t[t] for t in (0,4,16,32)],(0,4,16,32))/32-by_t[0])
            a0=np.array([score(v) for v in x["A_initial"]])
            rr={int(t):np.array([score(v) for v in vv]) for t,vv in x["A_return"].items()}
            measures[arm+"/retencion"]=float((rr[0]-a0).mean())
            for t in (0,4,8,16):
                measures[f"{arm}/A{t}"]=float(rr[t].mean())
            times=[next((t for t in (0,4,8,16) if rr[t][j]>=a0[j]-3),None) for j in (0,1)]
            measures[arm+"/recupera"]=float(100*np.mean([t is not None for t in times]))
            measures[arm+"/episodios"]=float(np.mean([16 if t is None else t for t in times]))
        for anatomy in ("din","fija"):
            measures[anatomy+"/archivo_ganancia"]=measures[anatomy+"_archivo/ganancia"]-measures[anatomy+"_reciente/ganancia"]
        for arm,obs in raw["intervention"].items():
            effect=[]
            for t in ("0","4"):
                by=np.array(obs["scores"][t])
                p=((by>0)+.5*(by==0))*100
                effect.append(p[0].mean(axis=(1,2))-p[1].mean(axis=(1,2)))
            for j,agent in enumerate(obs["agents"]):
                op,remove,protect=agent["action"]
                events.append(dict(league=i,member=j,arm=arm,op=op,remove=remove,protect=protect,
                                   reward_before=agent["recent_return"],now=float(effect[0][j]),four=float(effect[1][j])))
        rows.append(measures)
    ix=boot(panel+"/secundarios",n)
    est={k:ci([r[k] for r in rows],ix) for k in rows[0]}
    groups={}
    predicates={"todas":lambda r:True,"crecer":lambda r:r["op"]=="grow","reusar":lambda r:r["op"]=="reuse",
                "reactivar":lambda r:r["op"]=="wake","podar":lambda r:r["remove"]=="prune",
                "archivar":lambda r:r["remove"]=="park","proteger":lambda r:r["protect"],
                "retorno_previo_negativo":lambda r:r["reward_before"]<0,
                "retorno_previo_no_negativo":lambda r:r["reward_before"]>=0}
    for label,pred in predicates.items():
        group=[r for r in events if pred(r)]
        ids=sorted({r["league"] for r in group})
        g=dict(events=len(group),leagues=len(ids))
        if ids:
            denom=np.bincount([r["league"] for r in group],minlength=n)
            for k in ("now","four"):
                numer=np.bincount([r["league"] for r in group],[r[k] for r in group],minlength=n)
                d=denom[ix].sum(1)
                reps=numer[ix].sum(1)[d>0]/d[d>0]
                g[k]=dict(mean=float(numer.sum()/denom.sum()),lo=float(np.quantile(reps,.025)),hi=float(np.quantile(reps,.975)))
        groups[label]=g
    return dict(estimates=est,groups=groups,events=events,league_endpoints=rows)
