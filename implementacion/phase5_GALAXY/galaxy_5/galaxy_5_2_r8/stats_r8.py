from collections import Counter
import numpy as np

from neurodev_galaxy2.durability import load_json, save_json
from streams import ART,BUDGETS,EVAL_IDS

METHODS=("dynamic","fixed","dynamic_rule","fixed_other","no_archive","shared","dynamic_four","fixed_four")
METRICS=("retention","online","end_all","acquire","transfer","before_support","transfer_blank","few",
         "novel","forgetting","avg_hot","avg_stored","decisions")


def ci(values):
    v=np.asarray(values,dtype=float)
    if not len(v):
        return None
    draws=np.random.default_rng(581801).integers(0,len(v),(20000,len(v)))
    return dict(mean=float(v.mean()),ci=np.quantile(v[draws].mean(1),[.025,.975]).tolist(),n=len(v))


def grouped(rows,name,arms,caps,key):
    return np.array([np.mean([r["arms"][name]["metrics"][key] for r in rows
                           if r["rid"]==rid and r["cap"] in caps]) for rid in arms])


def summarize():
    rows=[load_json(ART/"scores"/f"{rid}_{o}_{k}.json") for rid in EVAL_IDS for o in (0,1) for k in BUDGETS]
    assert len(rows)==144 and all(set(r["arms"])==set(METHODS) for r in rows)
    result={}
    for budget,caps in (("tight",(1,2)),("1",(1,)),("2",(2,)),("4",(4,))):
        table={name:{} for name in METHODS}
        contrast={}
        for key in METRICS:
            vectors={p:grouped(rows,p,EVAL_IDS,caps,key) for p in METHODS}
            for name,v in vectors.items():
                table[name][key]=ci(v)
            pairs=(("dynamic","fixed"),("dynamic","dynamic_rule"),("dynamic","no_archive"),
                   ("dynamic","fixed_other"),("dynamic","shared"),("dynamic_four","fixed_four"))
            for a,b in pairs:
                record=ci(vectors[a]-vectors[b])
                record["win_tie_loss"]=[int(np.count_nonzero(f(vectors[a],vectors[b]))) for f in (np.greater,np.equal,np.less)]
                contrast.setdefault(a+"-"+b,{})[key]=record
        selected=[r for r in rows if r["cap"] in caps]
        structure={}
        recovery={}
        for name in METHODS:
            traces=[r["arms"][name] for r in selected]
            visits=[s for tr in traces for s in tr["stages"]]
            wakes=[s["wake_gain"] for s in visits if "wake_gain" in s]
            by_rid=[]
            for rid in EVAL_IDS:
                gains=[s["wake_gain"] for row in selected if row["rid"]==rid for s in row["arms"][name]["stages"] if "wake_gain" in s]
                if gains:
                    by_rid.append(np.mean(gains,axis=0))
            structure[name]=dict(actions=dict(Counter(s["action"]["op"] for s in visits)),
                removals=dict(Counter(s["action"]["remove"] for s in visits)),lost_cold=sum(s["lost_cold"] for s in visits),
                voluntary=sum(s["volunteered"] for s in visits),contractions=sum(s["withdrawn"] for s in visits),
                nonmonotone=sum(any(s["withdrawn"] for s in tr["stages"]) for tr in traces),
                stored_drops=sum(s["stored_drop"] for s in visits), peak_live=max(s["live"] for s in visits),
                peak_total=max(s["stored"] for s in visits),traces=len(traces),visits=len(visits),
                page_reads=sum(s["cold_reads"] for s in visits),read_requests=sum(s["requests"] for s in visits),
                wakes=len(wakes),wake_immediate=ci([a[0] for a in by_rid]),wake_post=ci([a[1] for a in by_rid]))
            recs=[tr["recovery"] for tr in traces]
            eligible=[r for r in recs if r["eligible"]]
            hits=[r["hit"] for r in eligible if r["hit"] is not None]
            recovery[name]=dict(eligible=len(eligible),n=len(recs),hits=len(hits),censored=len(eligible)-len(hits),
                hit_hist=dict(Counter(str(r["hit"]) for r in eligible)),
                median_observed=float(np.median(hits)) if hits else None,
                mean_capped=float(np.mean([16 if r["hit"] is None else r["hit"] for r in eligible])) if eligible else None,
                damage=float(np.mean([r["criterion_before"]-r["criterion_after"] for r in recs])),
                damaged_curve={str(j):float(np.mean([r["damaged"][str(j)] for r in eligible])) for j in (0,1,2,4,8,16)} if eligible else {},
                sham_curve={str(j):float(np.mean([r["sham"][str(j)] for r in eligible])) for j in (0,1,2,4,8,16)} if eligible else {})
        intersection=[]
        for row in selected:
            a,b=(row["arms"][k]["recovery"] for k in ("dynamic","fixed"))
            if a["eligible"] and b["eligible"]:
                advantage=(16 if a["hit"] is None else a["hit"])-(16 if b["hit"] is None else b["hit"])
                intersection.append((row["rid"],advantage,a["hit"] is None,b["hit"] is None))
        delta=[np.mean([v for label,v,*_ in intersection if label==rid]) for rid in EVAL_IDS if any(k[0]==rid for k in intersection)]
        recovery["paired"]=dict(n=len(intersection),mean_capped_delta=ci(delta),
                               censored_dynamic=sum(x[2] for x in intersection),censored_fixed=sum(x[3] for x in intersection))
        result[budget]=dict(table=table,contrasts=contrast,structure=structure,recovery=recovery)
    primary=result["tight"]["contrasts"]["dynamic-fixed"]
    gates=dict(retention=primary["retention"]["mean"]>=.02 and primary["retention"]["ci"][0]>0,
               acquisition=primary["acquire"]["ci"][0]>=-.02,transfer=primary["transfer"]["ci"][0]>=-.02)
    save_json(ART/"summary.json",dict(budgets=result,criteria=gates,adopt=all(gates.values()),
              recipients=len(EVAL_IDS),trajectories=len(rows)*len(METHODS),episodes_per_score=512))
