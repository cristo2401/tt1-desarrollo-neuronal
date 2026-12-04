"""League-paired estimates from all held lives, retaining failures and administrative censoring."""
from collections import Counter, defaultdict
import numpy as np
from design_r3 import (N,GROUP,HORIZON,PANELS,CAPS,ARMS,TASKS,CUTS,MASTERY,TOL,OUT,
                       case,seed,read_group,blockfile,save_json)
from endpoints_r3 import crossing,restricted

STATES=("exclusiva","compartida","residente_sin_servir","archivo","eliminada")

class Statistics:
    def __init__(self,panel):
        samples=np.random.default_rng(seed(panel,"intervalos")).integers(N,size=(10000,N))
        self.weights=np.zeros((len(samples),N))
        np.add.at(self.weights,(np.arange(len(samples))[:,None],samples),1)
        self.cache_den={}

    def estimate(self,rows,fn):
        num=np.zeros(N)
        den=np.zeros(N)
        for row in rows:
            value=fn(row)
            if value is not None:
                num[row["i"]]+=value
                den[row["i"]]+=1
        if not den.sum():
            return None
        key=den.astype(np.int32).tobytes()
        if key not in self.cache_den:
            self.cache_den[key]=self.weights@den
        sampled=self.cache_den[key]
        good=sampled>0
        ci=np.quantile((self.weights@num)[good]/sampled[good],[.025,.975])
        return [float(num.sum()/den.sum()),*map(float,ci)]


def thin(row):
    def scores(cut):
        return {s:v[cut] for s,v in row["curves"].items()}
    def examinations(cut):
        records={s:v[cut] for s,v in row["exams"].items()}
        return {s:[100*r["hits"]/r["trials"],100*(r["wins"]+.5*r["ties"])/r["games"]] for s,r in records.items()}
    events=row["events"]
    current=row["task"]
    h=row["checkpoint"]["body"][0]
    return dict(task=current,order=row["order"],start=scores(0),end=scores(-1),
                initial_exam=examinations(0),exam=examinations(-1),curve=row["curves"][current],
                fresh=row["fresh_curve"],n_params=16*(1+len(h["live"])+len(h["cold"])),
                anchors={t:a["score"] for t,a in row["anchors"].items()},
                prior={s:c["0"] for s,c in row["branch"].items() if "0" in c},
                post={s:c["96"] for s,c in row["branch"].items()},
                jump={s:sum(e["q_after"][s]-e["q_before"][s] for e in events) for s in row["curves"]},
                choices=Counter(e["choice"] for e in events),
                event_counts=dict(archivadas=sum(e["removal"]=="park" for e in events),
                                  podadas=sum(e["removal"]=="prune" for e in events),
                                  borradas_del_archivo=sum(len(e["old_cold_erased"]) for e in events)))


def load_lives(panel):
    lives=defaultdict(list)
    for first in range(0,N,GROUP):
        for block in range(5):
            for row in read_group(blockfile(panel,first,block))["rows"]:
                lives[tuple(row["key"])].append(thin(row))
    return lives


def matrix(lives,order):
    rows=[life for life in lives if life["blocks"][0]["order"]==order] if order else lives
    values=[]
    for b in range(5):
        cells={}
        for t in TASKS:
            subset=[l["blocks"][b] for l in rows if t in l["blocks"][b]["end"]]
            if subset:
                cells[t]=dict(n=len(subset),q=np.mean([r["end"][t] for r in subset]).item(),
                              empirical=np.mean([r["exam"][t][0] for r in subset]).item(),
                              match=np.mean([r["exam"][t][1] for r in subset]).item())
        values.append(cells)
    return dict(leagues=len(rows)//2,blocks=values)


def return_records(lives):
    result=[]
    for row in lives:
        blocks=row["blocks"]
        for b in (3,4):
            r=blocks[b];t=r["task"]
            base=next(s for s in blocks[:2] if s["task"]==t)
            original=base["end"][t]
            threshold=original-TOL
            result.append(dict(i=row["i"],j=row["j"],b=b,t=t,phase=1+blocks[0]["order"].index(t),
                               original=original,hit0=r["initial_exam"][t][0],hit_anchor=base["exam"][t][0],
                               start=r["start"][t],end=r["end"][t],curve=r["curve"],fresh=r["fresh"],
                               mastered=original>=MASTERY,
                               time=crossing(r["curve"],threshold),novice=crossing(r["fresh"],threshold),
                               first=crossing(base["curve"],threshold),branch=r["prior"][t]))
    return result


def recovery(records,statistics):
    mastered=[r for r in records if r["mastered"]]
    late=[r for r in mastered if r["time"]!=0]
    est=statistics.estimate
    def cohort(rows):
        def median(key):
            for k in range(HORIZON+1):
                if sum(r[key] is not None and r[key]<=k for r in rows)*2>=len(rows):
                    return k
            return None
        if not rows:
            return {"n":0}
        def rate(rows,key,k):
            return est(rows,lambda r:100*int(r[key] is not None and r[key]<=k))
        return dict(n=len(rows),n_leagues=len({r["i"] for r in rows}),
                    returned=sum(r["time"] is not None for r in rows),immediate=sum(r["time"]==0 for r in rows),
                    censored=sum(r["time"] is None for r in rows),new_censored=sum(r["novice"] is None for r in rows),
                    median=median("time"),new_median=median("novice"),
                    rm_time=est(rows,lambda r:restricted(r["time"])),rm_new=est(rows,lambda r:restricted(r["novice"])),
                    rm_saving=est(rows,lambda r:restricted(r["novice"])-restricted(r["time"])),
                    rm_first=est(rows,lambda r:restricted(r["first"])),
                    initial=est(rows,lambda r:r["original"]),arrival=est(rows,lambda r:r["start"]),
                    change=est(rows,lambda r:r["start"]-r["original"]),
                    empirical_change=est(rows,lambda r:r["hit0"]-r["hit_anchor"]),
                    cdf={str(k):rate(rows,"time",k) for k in CUTS},
                    new_cdf={str(k):rate(rows,"novice",k) for k in CUTS},
                    counts_by_game=[sum(r["time"] is not None and r["time"]<=k for r in rows) for k in range(97)],
                    new_counts_by_game=[sum(r["novice"] is not None and r["novice"]<=k for r in rows) for k in range(97)])
    def breakdown(rows):
        if not rows:
            return {"n":0}
        times=sorted(restricted(r["time"]) for r in rows)
        n=len(rows)
        reached=sum(r["time"] is not None for r in rows)
        return dict(n=n,immediate=sum(r["time"]==0 for r in rows),by_four=sum(r["time"] is not None and r["time"]<=4 for r in rows),
                    reached=reached,median=times[(n-1)//2] if reached*2>=n else None,
                    return_accuracy=est(rows,lambda r:r["start"]),anchor_accuracy=est(rows,lambda r:r["original"]),
                    restricted=est(rows,lambda r:restricted(r["time"])))
    strata={name:breakdown(sub) for name,sub in
            [(t,[r for r in mastered if r["t"]==t]) for t in ("A","B")]+
            [(f"adquisicion_{z}",[r for r in mastered if r["phase"]==z]) for z in (1,2)]+
            [(f"bloque_{z+1}",[r for r in mastered if r["b"]==z]) for z in (3,4)]+
            [(state,[r for r in mastered if r["branch"]["state"]==state]) for state in STATES]}
    return dict(strata=strata,total=len(records),n_mastered=len(mastered),mastery_pct=est(records,lambda r:100*r["mastered"]),
                initially_by_order={str(role):[sum(r["mastered"] for r in records if r["phase"]==role),
                                             sum(r["phase"]==role for r in records)] for role in (1,2)},
                unconditional_arrival=est(records,lambda r:r["start"]),
                unconditional_change=est(records,lambda r:r["start"]-r["original"]),
                by_task={t:dict(n=sum(r["t"]==t for r in records),
                                mastered=sum(r["t"]==t and r["mastered"] for r in records),
                                arrival=est([r for r in records if r["t"]==t],lambda r:r["start"])) for t in ("A","B")},
                acquired=cohort(mastered),below_at_arrival=cohort(late))


def anatomy(rows,stats):
    def metric(rows,fn):
        return stats.estimate(rows,fn)
    states={}
    for state in STATES:
        group=[r for r in rows if r["branch"]["state"]==state]
        states[state]=dict(n=len(group),n_current_shared=sum(bool(r["branch"]["shared_with"]) for r in group),
            n_shares_with_c=sum("C" in r["branch"]["shared_with"] for r in group),pct=metric(rows,lambda r:100*(r["branch"]["state"]==state)),
            change=metric(group,lambda r:r["branch"]["natural"]-r["original"]),
            available_gain=metric(group,lambda r:None if r["branch"]["original_available"] is None else
                                  r["branch"]["original_available"]-r["branch"]["natural"]),
            q=metric(group,lambda r:r["branch"]["natural"]),
            forced=metric(group,lambda r:r["branch"]["original_available"]))
    return dict(n=len(rows),states=states,copy_descendants=sum(r["branch"]["copy_descendant"] for r in rows),
                common=metric(rows,lambda r:r["branch"]["common_effect"]),
                local_route=metric(rows,lambda r:r["branch"]["local_route_effect"]))


def life_endpoints(row):
    blocks=row["blocks"]
    first,second=blocks[0]["task"],blocks[1]["task"]
    at_c=blocks[2];last=blocks[-1]
    ans={f"after_c_{s}":at_c["end"][s] for s in TASKS}
    ans.update(after_c_old=(at_c["end"]["A"]+at_c["end"]["B"])/2,after_c_first=at_c["end"][first],
               after_c_second=at_c["end"][second],first_after_second=blocks[1]["end"][first],
               first_end=blocks[0]["end"][first],second_end=blocks[1]["end"][second],
               final_mean=np.mean(list(last["end"].values())).item(),
               final_empirical=np.mean([v[0] for v in last["exam"].values()]).item(),
               final_match=np.mean([v[1] for v in last["exam"].values()]).item(),
               final_active=32.,final_stored=last["n_params"])
    for t in ("A","B","C"):
        ans["final_"+t]=last["end"][t]
    ans["during_c_net"]=np.mean([at_c["end"][s]-at_c["start"][s] for s in ("A","B")]).item()
    ans["during_c_structural"]=np.mean([at_c["jump"][s] for s in ("A","B")]).item()
    ans["during_c_training"]=ans["during_c_net"]-ans["during_c_structural"]
    return ans


def panel_results(panel):
    stats=Statistics(panel)
    lives=load_lives(panel)
    outcomes={};paired={};rr={};by_arm={}
    for cap in CAPS:
        for arm in ARMS:
            rows=[dict(i=i,j=j,blocks=blocks) for (i,c,a,j),blocks in sorted(lives.items()) if c==cap and a==arm]
            returns=return_records(rows)
            rr[cap,arm]=returns
            for r in rows:
                r["metrics"]=life_endpoints(r)
            by_arm[cap,arm]=rows
            post_c=[]
            for r in rows:
                block=r["blocks"][2]
                for t in ("A","B"):
                    if block["anchors"][t]>=MASTERY:
                        post_c.append(dict(i=r["i"],original=block["anchors"][t],branch=block["post"][t]))
            raw=lambda field:sum((Counter(s[field]) for r in rows for s in r["blocks"]),Counter())
            orders=["ABCAB","ABCBA","BACAB","BACBA"]
            outcomes[f"{cap}_{arm}"]=dict(n_lives=len(rows),
                endpoints={m:stats.estimate(rows,lambda r:r["metrics"][m]) for m in rows[0]["metrics"]},
                matrices={k:matrix(rows,k) for k in orders},all_orders=matrix(rows,None),
                recovery=recovery(returns,stats),anatomy_after_c=anatomy(post_c,stats),
                anatomy_at_return=anatomy([r for r in returns if r["mastered"]],stats),
                actions=dict(raw("choices")),physical_events=dict(raw("event_counts")))
        reuse=by_arm[cap,"reusar"];dynamic=by_arm[cap,"integrado"]
        pairs=[dict(i=d["i"],d=d["metrics"],r=r["metrics"]) for d,r in zip(dynamic,reuse,strict=True)]
        compare={m:stats.estimate(pairs,lambda r:r["d"][m]-r["r"][m]) for m in pairs[0]["d"]}
        pair_returns=[]
        for d,r in zip(rr[cap,"integrado"],rr[cap,"reusar"],strict=True):
            if (d["i"],d["j"],d["b"],d["t"])!=(r["i"],r["j"],r["b"],r["t"]):
                raise ValueError("retornos sin emparejar")
            pair_returns.append(dict(i=d["i"],d=d,r=r))
        common=[v for v in pair_returns if v["d"]["mastered"] and v["r"]["mastered"]]
        compare.update(return_all=stats.estimate(pair_returns,lambda v:v["d"]["start"]-v["r"]["start"]),
            common_n=len(common),common_return=stats.estimate(common,lambda v:v["d"]["start"]-v["r"]["start"]),
            common_immediate_pp=stats.estimate(common,lambda v:100*(int(v["d"]["time"]==0)-int(v["r"]["time"]==0))),
            common_time_saved=stats.estimate(common,lambda v:restricted(v["r"]["time"])-restricted(v["d"]["time"])))
        paired[str(cap)]=compare
    example=next(r for r in by_arm[2,"integrado"] if r["blocks"][0]["order"]=="ABCAB" and r["j"]==0)
    trail=[]
    for b,s in enumerate(example["blocks"]):
        trail.append(dict(block=b+1,rule=s["task"],end=s["end"],
                          branches={t:{k:v[k] for k in ("origin","source","state","shared_with","natural","original_available")}
                                    for t,v in s["post"].items()}))
    return dict(arms=outcomes,paired=paired,example=dict(league=example["i"],member=0,trail=trail))


def analyze():
    result={p:panel_results(p) for p in PANELS}
    save_json(OUT/"resultados.json",result)
    return result
