"""All reported contrasts retain paired leagues as the unit of inference."""
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from design_r1 import (GAMES,PANELS,GROUP,CUTS,PAIRS,TWINS,ACTIONS,LEAGUE_ARMS,OUT,path,load_json,
                       band,save_json,digest)
from trigger_r1 import Frozen

def summarize(kind,game,panel,ctl):
    rows=[]
    compute=0.
    for first in range(0,PANELS[panel],GROUP):
        record=load_json(path(kind,game,panel,first))
        rows.extend(record["rows"])
        compute+=record["cpu_s"]
    n=PANELS[panel]
    assert [(r["league"],r["member"]) for r in rows]==[(i,j) for i in range(n) for j in (0,1)]
    drows=len(rows)
    arms=TWINS if kind=="gemelos" else LEAGUE_ARMS
    scores={a:np.asarray([r["actions"][a]["scores"] for r in rows]) for a in arms}
    scores={a:np.concatenate((v, v[:,:,:2].mean(axis=-1,keepdims=True)),axis=-1) for a,v in scores.items()}
    # Columns A, B, official tournament result, balanced skill.
    def interval(x,keep=None):
        v=np.asarray(x).reshape(n,2)
        if keep is None:
            return band(v.mean(1),panel)
        k=np.asarray(keep,dtype=bool).reshape(n,2)
        selected=k.any(1)
        if not selected.any():
            return None
        per=np.where(k,v,0).sum(1)[selected]/k.sum(1)[selected]
        return band(per,panel)
    def curve(v):
        return [[interval(v[:,t,j]) for j in range(4)] for t in range(len(CUTS))]
    anchor=np.array([r["anchor"][0] for r in rows])
    birth=np.array([r["newborn"][0] for r in rows])
    mastered=np.array([r["qualify"] for r in rows])>=(60 if game=="morpho" else 75)
    base=scores["reusar"]
    summary=dict(n_leagues=n,members=drows,cpu_s=compute,
                 anchor=dict(birth=interval(birth),educated=interval(anchor),gain=interval(anchor-birth),
                             qualified=int(mastered.sum()),leagues=int(mastered.reshape(n,2).any(1).sum())),
                 arms={}, contrasts={})
    for arm in arms:
        v=scores[arm]
        cases=[r["actions"][arm] for r in rows]
        ev=[e for c in cases for e in c["events"]]
        area=np.zeros((len(v),len(CUTS)))
        for t in range(1,len(CUTS)):
            delta=(v-base)[:,:,3]
            area[:,t]=area[:,t-1]+.5*(CUTS[t]-CUTS[t-1])*(delta[:,t]+delta[:,t-1])
        cumulative=[interval(area[:,t]/CUTS[t]) if t else [0.,0.,0.] for t in range(len(CUTS))]
        def crossing(j):
            return next((CUTS[t] for t in range(1,len(CUTS)) if all(c[j]>0 for c in cumulative[t:])),None)
        summary["arms"][arm]=dict(curve=curve(v),dif=curve(v-base),cumulative=cumulative,
             break_even=crossing(0),break_even_ci=crossing(1),retention=interval(v[:,-1,0]-anchor),
             mastered_retention=interval(v[:,-1,0]-anchor,mastered),
             mastered_retention_vs_reuse=interval(v[:,-1,0]-base[:,-1,0],mastered),
             choices=dict(Counter(e["choice"] for e in ev)),ops=dict(Counter(e["op"] for e in ev)),
             events=len(ev),grow=sum(e["op"]=="grow" for e in ev),
             displaced=sum(bool(e["lost_resident"]) for e in ev),park=sum(e["removal"]=="park" for e in ev),
             prune=sum(e["removal"]=="prune" for e in ev),cold_lost=sum(len(e["old_cold_erased"]) for e in ev),
             cut_routes=sum(len(e["lost_routes"]) for e in ev),reroutes=sum(len(e["reassigned"]) for e in ev),
             reconnected=sum(len(e["restored_routes"]) for e in ev),
             max_site_tv=max(e["site_tv"] for e in ev),mean_site_tv=float(np.mean([e["site_tv"] for e in ev])),
             body_average=float(np.mean([c["body_sum"]/64 for c in cases])),
             body_max=max(max(s["total"] for s in c["costs"]) for c in cases),
             ref_average=float(np.mean([c["reference_sum"]/64 for c in cases])))
    contrasts=(("copia","brusca"),("gradual","copia"),("copia","solo_ruta"),("solo_ruta","reusar"),
               ("reconectar","gradual")) if kind=="gemelos" else (("aprendido","r13"),("aprendido","gradual"))
    for a,b in contrasts:
        summary["contrasts"][a+"-"+b]=curve(scores[a]-scores[b])
    if kind=="gemelos":
        events=[r["actions"]["gradual"]["events"][0] for r in rows]
        native=[r["actions"]["r13"]["events"][0] for r in rows]
        flags={"hay_plaza":[not e["lost_resident"] for e in events],
               "desplaza":[bool(e["lost_resident"]) for e in events],
               "r13_crece":[e["op"]=="grow" for e in native],
               "r13_reusa":[e["op"]=="reuse" for e in native],
               "ruta_recuperable":[bool(r["actions"]["reconectar"]["events"][0]["restored_routes"]) for r in rows]}
        summary["subgroups"]={}
        for key,flag in flags.items():
            f=np.array(flag)
            summary["subgroups"][key]=dict(members=int(f.sum()),leagues=int(f.reshape(n,2).any(1).sum()),
                outcomes={a:[interval((scores[a]-base)[:,t,3],f) for t in range(len(CUTS))]
                          for a in ("r13","gradual","copia","brusca")},
                reconnection=[interval((scores["reconectar"]-scores["gradual"])[:,t,3],f) for t in range(len(CUTS))])
        x=np.array([r["features"] for r in rows])
        yy=np.column_stack([scores[a][:,2:,3].mean(1)-base[:,2:,3].mean(1) for a in ACTIONS])
        pred=ctl.predict(x)
        ids=ctl.indices(x)
        def corr(p,obs):
            if np.ptp(p)==0 or np.ptp(obs)==0:
                return None
            return float(spearmanr(p,obs).statistic)
        summary["predictions"]=dict(choices=np.bincount(ids,minlength=3).tolist(),
            chosen_gain=interval(yy[np.arange(drows),ids]),observed_best=interval(yy.max(1)),
            correlations=[corr(pred[:,i],yy[:,i+1]) for i in (0,1)],
            mae=[float(np.abs(pred[:,i]-yy[:,i+1]).mean()) for i in (0,1)])
    return summary

def volume(kind,game,panel):
    n=PANELS[panel]
    raw=7 if kind=="gemelos" else 4
    per=2*PAIRS*(2 if game=="morpho" else 1)
    offset=sum(2*GROUP*(i//GROUP%4)*16 for i in range(0,n,GROUP)) if kind=="gemelos" else 0
    return dict(education_and_exposure=2*n*(48+4)+offset,practice=2*n*raw*64,
                exams=2*n*per*(3+raw*len(CUTS)))

def analyze():
    f=Frozen(load_json(OUT/"controlador.json"))
    results={}
    for panel in ("principal","replica"):
        results[panel]={}
        for g in GAMES:
            isolated=summarize("gemelos",g,panel,f)
            league=summarize("ligas",g,panel,f)
            final=league["arms"]["aprendido"]["dif"][-1]
            gates=dict(retention_A=final[0][1]>-3)
            if g=="consigna":
                gates["balanced_improvement"]=final[3][0]>=3 and final[3][1]>0
            else:
                gates["balanced_floor"]=final[3][1]>-3
            results[panel][g]=dict(gemelos=isolated,ligas=league,conditions=gates)
    volume_by={f"{k}/{p}/{g}":volume(k,g,p) for p in PANELS for g in GAMES
               for k in (("gemelos",) if p in ("desarrollo","seleccion") else ("gemelos","ligas"))}
    totals={key:sum(row[key] for row in volume_by.values()) for key in next(iter(volume_by.values()))}
    passed=all(all(results[p][g]["conditions"].values()) for p in results for g in GAMES)
    payload=dict(panels=results,pass_replacement=passed,volume_per_group=volume_by,volume=totals,
                 total_games=sum(totals.values()),columns=["A","B","puntos_oficiales","balance_AB"])
    save_json(OUT/"resultados.json",payload)
    return payload
