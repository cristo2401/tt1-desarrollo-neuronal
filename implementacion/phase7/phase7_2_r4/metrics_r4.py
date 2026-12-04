"""Registered study endpoints with league-clustered paired uncertainty and physical side effects."""
from collections import Counter,defaultdict
from functools import partial
import numpy as np
from design_r4 import (OUT,SIZES,HELD,GROUP,CUTS,HORIZON,CONFIGS,ARMS,TASKS,MASTERY,TOL,seed,
                       read_group,blockfile,load_json,save_json,verify,sha)
from endpoints_r3 import crossing,restricted

def avg(values):
    return float(np.mean(values))

def thin(row):
    t=row["task"];b=row["block"];order=row["order"]
    evs=row["events"];entry=evs[0]
    assert entry["entry"] and entry["e"]==0
    curve=row["curves"][t]
    end={s:v[-1] for s,v in row["curves"].items()}
    empirical={s:100*v[-1]["hits"]/v[-1]["trials"] for s,v in row["exams"].items() if v}
    arrival_emp=100*row["exams"][t][0]["hits"]/row["exams"][t][0]["trials"] if row["exams"][t] else None
    actions=Counter(e["choice"] for e in evs)
    wakes=[]
    for e in evs:
        if e["choice"]!="reactivar":
            continue
        _,source,victim,slot=e["menu"][e["selected"]]
        others=[s for s,v in e["src0"].items() if v==victim and s!=t]
        delta=[e["q1"][s]-e["q0"][s] for s in others]
        wakes.append(dict(entry=e["entry"],actual=source==e["src1"][t],target=e["q1"][t]-e["q0"][t],
                          displaced=others,shifts=delta,block_end=[end[s]-e["q0"][s] for s in others],
                          harm=sum(v < -10. for v in delta),slot=slot))
    ret=None
    if b>=3:
        ref=row["anchors"][t]
        src=ref["source"]
        state=("activa" if entry["src0"][t]==src else "residente" if src in entry["before"]["live"]
               else "archivo" if src in entry["before"]["cold"] else "eliminada")
        goal=ref["score"]-TOL
        ret=dict(original=ref["score"],master=ref["score"]>=MASTERY,pre=entry["q0"][t],zero=curve[0],
                 cue_gain=curve[0]-entry["q0"][t],empirical=arrival_emp,
                 other_immediate=avg([entry["q1"][s]-entry["q0"][s] for s in end if s!=t]),
                 others_terminal=avg([end[s] for s in end if s!=t]),end=end[t],state=state,entry=entry["choice"],
                 routes_original=src==entry["src1"][t],time=crossing(curve,goal),fixed=crossing(curve,90.),
                 newcomer=crossing(row["fresh"],goal) if row["fresh"] else None,
                 role=order.index(t)+1,task=t,b=b)
    return dict(end=end,empirical=empirical,ret=ret,wakes=wakes,counts=dict(actions),
                choices=len(evs),legal=sum(bool(e["before"]["cold"]) for e in evs),
                old_erased=sum(len(set(e["before"]["cold"])-set(e["after"]["cold"])-set(e["after"]["live"])) for e in evs),
                total=evs[-1]["after"]["total"],records=sum(len(x) for x in row["cards"]["rows"].values()))

def load_split(split):
    data=defaultdict(list)
    for first in range(0,SIZES[split],GROUP):
        for b in range(5):
            for row in read_group(blockfile(split,first,b))["rows"]:
                data[tuple(row["key"])].append(thin(row))
    return data

def life_values(blocks):
    returns=[v["ret"] for v in blocks[3:]]
    out=dict(arrival=avg([r["zero"] for r in returns]),pre=avg([r["pre"] for r in returns]),
             other_instant=avg([r["other_immediate"] for r in returns]),
             other_end=avg([r["others_terminal"] for r in returns]),
             balanced_returns=avg([avg(list(b["end"].values())) for b in blocks[3:]]),
             final=avg(list(blocks[-1]["end"].values())),rm90=avg([restricted(r["fixed"]) for r in returns]),
             archived_erased=sum(b["old_erased"] for b in blocks),
             wake_count=sum(len(b["wakes"]) for b in blocks),storage=blocks[-1]["total"],
             card_count=blocks[-1]["records"],c_after_training=blocks[2]["end"]["C"],c_final=blocks[-1]["end"]["C"])
    if returns[0]["empirical"] is not None:
        out["sampled_arrival"]=avg([r["empirical"] for r in returns])
        out["sampled_final"]=avg(list(blocks[-1]["empirical"].values()))
    return out

def calibrate_policy():
    data=load_split("calibracion")
    vals=defaultdict(list)
    for (_,_,arm,_),blocks in data.items():
        vals[arm].append(life_values(blocks))
    def means(rows):
        return {k:avg([r[k] for r in rows]) for k in rows[0]}
    stats={k:means(v) for k,v in vals.items()}
    scores={}
    for config in CONFIGS:
        v=stats[config]
        scores[config]=(.45*v["arrival"]+.35*v["balanced_returns"]+.20*100*(1-v["rm90"]/HORIZON)
                        -3*max(0.,stats["r3"]["final"]-3-v["final"]))
    config=max(CONFIGS,key=scores.get)
    save_json(OUT/"politica_congelada.json",dict(config=config,scores=scores,calibration=stats,
              model_sha=sha(OUT/"selector.json.gz"),register_sha=sha(OUT/"registro_sello.json")))
    print(f"Calibración: {config}, puntuaciones {scores}",flush=True)

class Intervals:
    def __init__(self,split):
        size=SIZES[split]
        draws=np.random.default_rng(seed("r4-intervalos",split)).integers(size,size=(10000,size))
        self.w=np.zeros((len(draws),size))
        np.add.at(self.w,(np.arange(len(draws))[:,None],draws),1)
        self.size=size;self.den={}
    def metric(self,rows,f):
        num=np.zeros(self.size);den=np.zeros(self.size)
        for row in rows:
            value=f(row)
            if value is not None:
                num[row["i"]]+=value
                den[row["i"]]+=1
        if den.sum()==0:
            return None
        key=den.tobytes()
        if key not in self.den:
            self.den[key]=self.w@den
        mass=self.den[key];good=mass>0
        lo,hi=np.quantile((self.w@num)[good]/mass[good],[.025,.975])
        return list(map(float,(num.sum()/den.sum(),lo,hi)))

def rate(r,k=0):
    return 100.*(r["time"] is not None and r["time"]<=k)

def recover(rows,est):
    if not rows:
        return dict(n=0)
    reached=sum(r["time"] is not None for r in rows)
    med=next((i for i in range(97) if sum(r["time"] is not None and r["time"]<=i for r in rows)*2>=len(rows)),None)
    lag=[r for r in rows if r["time"]!=0]
    return dict(n=len(rows),n_leagues=len({r["i"] for r in rows}),reached=reached,immediate=sum(r["time"]==0 for r in rows),
                pending=len(rows)-reached,median=med,zero=est(rows,lambda r:r["zero"]),anchor=est(rows,lambda r:r["original"]),
                rm=est(rows,lambda r:restricted(r["time"])),rm_new=est(rows,lambda r:restricted(r["newcomer"])),
                n_below=len(lag),saving_new_below=est(lag,lambda r:restricted(r["newcomer"])-restricted(r["time"])),
                cdf={str(k):est(rows,lambda r:rate(r,k)) for k in CUTS},
                cdf_games=[sum(r["time"] is not None and r["time"]<=k for r in rows)/len(rows)*100 for k in range(97)])
    
def summarize(split):
    stat=Intervals(split);est=stat.metric
    data=load_split(split)
    life={a:[] for a in ARMS};returns={a:[] for a in ARMS};res={}
    for (i,_,a,j),bs in sorted(data.items()):
        life[a].append(dict(i=i,j=j,blocks=bs,v=life_values(bs)))
        returns[a]+=[dict(i=i,j=j,**s["ret"]) for s in bs[3:]]
    for a in ARMS:
        rows=life[a];rr=returns[a]; mastered=[r for r in rr if r["master"]]
        wakes=[dict(i=l["i"],**w) for l in rows for b in l["blocks"] for w in b["wakes"]]
        vd=[dict(i=w["i"],s=v,end=z) for w in wakes for v,z in zip(w["shifts"],w["block_end"],strict=True)]
        archived=[r for r in mastered if r["state"]=="archivo"]
        action_counts=sum((Counter(b["counts"]) for l in rows for b in l["blocks"]),Counter())
        strata={f"primera_{j}":recover([r for r in mastered if r["role"]==j],est) for j in (1,2)}
        for t in ("A","B"):
            strata[t]=recover([r for r in mastered if r["task"]==t],est)
        orders={}
        for order in ("ABCAB","ABCBA","BACAB","BACBA"):
            sub=[l for l in rows if case_order(split,l["i"])==order]
            orders[order]=[{t:avg([l["blocks"][b]["end"][t] for l in sub]) for t in sub[0]["blocks"][b]["end"]} for b in range(5)]
        res[a]=dict(lives=len(rows),metrics={k:est(rows,lambda r:r["v"][k]) for k in rows[0]["v"]},
                    all_returns=len(rr),recovery=recover(mastered,est),strata=strata,matrices=orders,
                    actions=dict(action_counts),legal=sum(b["legal"] for r in rows for b in r["blocks"]),
                    wakes=dict(n=len(wakes),arrival=sum(w["entry"] for w in wakes),served=sum(w["actual"] for w in wakes),
                               with_displaced=sum(bool(w["displaced"]) for w in wakes),skill_displacements=len(vd),
                               delta_target=est(wakes,lambda w:w["target"]),delta_victim=est(vd,lambda z:z["s"]),
                               delta_victim_end=est(vd,lambda z:z["end"]),victim_below10=sum(z["s"] < -10 for z in vd)),
                    archive=dict(n=len(archived),requested=sum(r["entry"]=="reactivar" for r in archived),
                                 regained_original=sum(r["routes_original"] for r in archived),
                                 natural=est(archived,lambda r:r["pre"]),post=est(archived,lambda r:r["zero"]),
                                 strict=sum(r["time"]==0 for r in archived)))
    paired={}
    for other in ("r3","siempre","siempre_cambio","sin_reactivar"):
        lr=[]
        for x,y in zip(life["selectivo"],life[other],strict=True):
            assert (x["i"],x["j"])==(y["i"],y["j"])
            lr.append(dict(i=x["i"],x=x["v"],y=y["v"]))
        effects={k:est(lr,lambda r:r["x"][k]-r["y"][k]) for k in lr[0]["x"]}
        rr=[]
        for x,y in zip(returns["selectivo"],returns[other],strict=True):
            assert (x["i"],x["j"],x["b"],x["task"])==(y["i"],y["j"],y["b"],y["task"])
            if x["master"] and y["master"]:
                rr.append(dict(i=x["i"],x=x,y=y))
        effects.update(joint=len(rr),immediate=est(rr,lambda r:rate(r["x"])-rate(r["y"])),
                       saved=est(rr,lambda r:restricted(r["y"]["time"])-restricted(r["x"]["time"])),
                       reference_difference=est(rr,lambda r:r["x"]["original"]-r["y"]["original"]))
        paired[other]=effects
    p=paired["r3"]
    gates=dict(arrival=p["arrival"][1]>0,immediate=p["immediate"][1]>0,
               time=p["saved"][1]>0,final_noninferior=p["final"][1]>-3,
               archive_specific=paired["sin_reactivar"]["arrival"][1]>0)
    return dict(arms=res,paired=paired,gates=gates)

def case_order(split,i):
    from design_r4 import world,case
    return "".join(case(world(split),i)["order"])

def analyze():
    for p in HELD:
        verify(OUT/(p+"_sello.json"))
    d={p:summarize(p) for p in HELD}
    d["adopt"]=all(all(d[p]["gates"].values()) for p in HELD)
    save_json(OUT/"resultados.json",d)
    print("Contrastes calculados", d["adopt"],flush=True)
