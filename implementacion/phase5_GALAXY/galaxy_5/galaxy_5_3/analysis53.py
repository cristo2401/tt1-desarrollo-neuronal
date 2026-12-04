"""Blind scoring of frozen coefficients and censored recovery, with the life as inferential unit."""
from collections import Counter
import numpy as np

from common53 import ART,N,PANELS,STEPS,interval,ratio
from life53 import ARITY,CAPS,DOMAINS,METHODS,MODES,Learner,balanced,evaluate_weights
from neurodev_galaxy2.durability import load_json,save_json


def name(p,i,c,mode):
    return f"{p}_{i:02}_{c}_{mode}.json"


def route_map(learning):
    # Post-hoc naming of unsupervised clusters, using first-pass assignments only.
    mapping={}
    for d in range(4):
        block=[r for r in learning if r["task"]//2==d]
        identity=sum(r["task"]==r["inferred"] for r in block)
        swap=len(block)-identity
        for bit in (0,1):
            mapping[2*d+bit]=2*d+(1-bit if swap>identity else bit)
    return mapping


def recovery(row,target,score):
    pre=score(row["before"]);arrival=score(row["arrival"])
    values={str(k):score(row["steps"][str(k)]) for k in STEPS if k}
    if max(pre,arrival)>=target:step=0
    else:step=next((k for k in STEPS if k and values[str(k)]>=target),None)
    return dict(pre=pre,arrival=arrival,by_step=values,step=step,restored=step is not None,
                examples=16*(12 if step is None else step))


def score_track(track,judges,frozen_env,mode):
    learned=track["learning"]; frozen=track["inference"]
    mapping=route_map(learned)
    results=[]; metrics=Counter(); actions=Counter()
    for task,(x,y,k,oracle) in enumerate(judges):
        def score(w): return evaluate_weights(w,x,y,k)
        events=[r for r in learned if r["task"]==task]
        record=next(r for r in frozen if r["task"]==task)
        last=score(events[-1]["steps"]["12"]);retained=score(record["weights"])
        new=score(events[0]["arrival"]); first=score(events[0]["steps"]["12"])
        chance=1/k
        q=dict(task=task,domain=DOMAINS[task//2],chance=chance,sensory_ceiling=balanced(oracle,y,k),
               arrival=new,transfer=new-score(np.zeros((2,8))),acquire=first,last=last,
               retention=retained,forgetting=last-retained,anchor=last>=chance+.10,
               routing=float(mapping[record["inferred"]]==task))
        hist={}
        for study,rows in track["recovery"].items():
            row=next(r for r in rows if r["task"]==task)
            item=recovery(row,last-.02,score)
            hist[study]=item
            q[study+"_post"]=item["by_step"]["12"]
        results.append(dict(**q,recovery=hist))
    for k in ("sensory_ceiling","arrival","transfer","acquire","last","retention","forgetting","routing",
              "continued_post","zeroed_post","scratch_post"):
        metrics[k]=float(np.mean([r[k] for r in results]))
    # Common cross-family grouping is experienced first in either text or CIFAR, then in the other modality.
    seen=list(dict.fromkeys(r["task"] for r in learned))
    alias=next(t for t in reversed(seen) if t in (0,6))
    metrics["alias_transfer"]=results[alias]["transfer"]
    end=Learner.restore(track["final"])
    after=[]
    for task,k,sig in frozen_env:
        tag,_=end.resolve(mode,task,k,sig,False)
        x,y,arity,_=judges[task]
        after.append(evaluate_weights(end.readout(tag),x,y,arity))
    metrics["after_third"]=float(np.mean(after))
    curve=[r["parameters"] for r in learned]
    metrics.update(mean_params=float(np.mean(curve)),peak_params=max(curve),seconds=track["seconds"])
    for row in learned:
        a=row["plan"]["action"]
        actions.update({a["op"]:1})
        if a["remove"]!="none":actions[a["remove"]]+=1
        actions["protected"]+=int(row["plan"]["protect"])
        actions["lost_ids"]+=row["lost"]
    actions["visits"]=len(learned)
    actions["shrink_visits"]=sum(q<p for p,q in zip(curve[:-1],curve[1:],strict=True))
    return dict(metrics=dict(metrics),tasks=results,actions=dict(actions))


def aggregate(panel,mode):
    groups=[[load_json(ART/"scores"/name(panel,i,c,mode)) for c in CAPS] for i in range(N)]
    def vector(method,k):return np.array([np.mean([u["arms"][method]["metrics"][k] for u in group]) for group in groups])
    metric_names=list(groups[0][0]["arms"]["paired"]["metrics"])
    tables={m:{k:interval(vector(m,k)) for k in metric_names} for m in METHODS}
    contrasts={m:{k:interval(vector("paired",k)-vector(m,k)) for k in metric_names} for m in METHODS if m!="paired"}
    domains={}; anatomy={}; rec={}
    for m in METHODS:
        counts=Counter()
        for group in groups:
            for row in group:counts.update(row["arms"][m]["actions"])
        anatomy[m]=dict(counts)
        domains[m]={}
        for domain in DOMAINS:
            vals=[[t for row in g for t in row["arms"][m]["tasks"] if t["domain"]==domain] for g in groups]
            domains[m][domain]={k:interval([np.mean([t[k] for t in v]) for v in vals]) for k in
                                ("retention","sensory_ceiling","acquire","last","forgetting","transfer","routing")}
        anchors=[[t for row in g for t in row["arms"][m]["tasks"] if t["anchor"]] for g in groups]
        den=[len(v) for v in anchors]
        out={}
        for typ in ("continued","zeroed","scratch"):
            hits=[sum(t["recovery"][typ]["restored"] for t in group) for group in anchors]
            spent=[sum(t["recovery"][typ]["examples"] for t in group) for group in anchors]
            zero=[sum(t["recovery"][typ]["step"]==0 for t in group) for group in anchors]
            out[typ]=dict(restored=sum(hits),censored=sum(den)-sum(hits),at_arrival=sum(zero),
                          recovery_rate=ratio(hits,den),restricted_examples=ratio(spent,den))
        for k in ("zeroed","scratch"):
            out["continued_minus_"+k]={field:ratio([sum(t["recovery"]["continued"][field]-t["recovery"][k][field] for t in g)
                                                      for g in anchors],den) for field in ("examples","restored")}
        rec[m]=dict(anchors=sum(den),possible=N*len(CAPS)*8,**out)
    by_cap={str(cap):{m:{k:interval([g[i]["arms"][m]["metrics"][k] for g in groups]) for k in
                          ("retention","acquire","mean_params","peak_params")} for m in METHODS} for i,cap in enumerate(CAPS)}
    return dict(table=tables,contrasts=contrasts,domains=domains,actions=anatomy,recovery=rec,by_capacity=by_cap)


def summarize():
    out={}
    for panel in PANELS:
        modes={m:aggregate(panel,m) for m in MODES}
        def paired(mode,life,metric):
            return np.mean([load_json(ART/"scores"/name(panel,life,c,mode))["arms"]["paired"]["metrics"][metric] for c in CAPS])
        delta=interval([paired("known",i,"retention")-paired("inferred",i,"retention") for i in range(N)])
        vs=modes["inferred"]["contrasts"]["fixed"]
        confirm=vs["retention"]["mean"]>=.01 and vs["retention"]["ci"][0]>0 and vs["acquire"]["ci"][0]>=-.02
        out[panel]=dict(modes=modes,known_minus_inferred_retention=delta,confirm=bool(confirm))
    save_json(ART/"summary.json",dict(panels=out,superiority=all(p["confirm"] for p in out.values()),
              tested_lives=N*2,paired_budget=dict(resident=CAPS,archive=1,replay=48,support=8,current=16,rehearsal=8,
              steps=12,head_count=2,mac_per_gradient_step=1536,physical_previews=16,ordinary_and_protected_previews=8),
              risk=load_json(ART/"risk"/"summary.json")["confirmed"]))
