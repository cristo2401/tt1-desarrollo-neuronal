"""Lineage-level inference for the registered factorial, deployment and rare-event outcomes."""
from collections import Counter

import numpy as np

from arena_r13 import ART,CAPS,EVAL_IDS,MAIN_PANELS,PANELS
from development import Plan
from neurodev_galaxy2.durability import load_json, save_json
from policy_r13 import ARMS,PRIMARY,REFERENCES
from report_r12 import draws,estimate
from train_r13 import CLEAR

AUTO = ("r11","r12",PRIMARY)


def repeats(panel):
    return range(4) if panel in MAIN_PANELS else range(1)


def name(rid,panel,rep,order,cap):
    return f"{rid}_{panel}_{rep}_{order}_{cap}.json"


def ratio(numerator,denominator):
    n,d = np.array(numerator),np.array(denominator)
    if int(d.sum())==0:
        return dict(mean=None,ci=None,valid_draws=0)
    ix = draws(len(n))
    ds = d[ix].sum(axis=1)
    valid = ds>0
    samples = n[ix].sum(axis=1)[valid]/ds[valid]
    return dict(mean=float(n.sum()/d.sum()),ci=np.quantile(samples,[.025,.975]).tolist(),valid_draws=int(valid.sum()))


def groups_for(panel):
    return [[load_json(ART/"scores"/name(rid,panel,rep,order,cap))
             for rep in repeats(panel) for order in (0,1) for cap in CAPS] for rid in EVAL_IDS]


def vectors(groups,methods,source):
    result = {}
    for method in methods:
        per_reader = [[r[source][method]["metrics"] for r in g if method in r[source]] for g in groups]
        if not all(per_reader):
            raise ValueError("empty comparison group")
        result[method] = {k:np.array([np.mean([s[k] for s in reader]) for reader in per_reader]) for k in per_reader[0][0]}
    return result


def diagnostics(groups):
    fields = ("states","first_pos","second_pos","eligible","positive","negative","same_oracle_class","oracle_clear_both")
    counters = {key:[] for key in fields}
    arrays = {m:{k:[] for k in ("true","false","near_optimal","protect","regret","gain","local_gain")} for m in ARMS}
    cross = []
    for reader in groups:
        counts = Counter()
        measures = {m:Counter() for m in ARMS}
        cross_regret = 0.
        for scored in reader:
            for row in scored["forks"]:
                plans = [Plan.unpack(p) for p in row["plans"]]
                kinds = np.asarray([p.kind for p in plans])
                p = kinds=="adapt"
                results = np.asarray(row["outcomes"])
                u,j = results[:,:,0],results[:,:,1]
                best = j.max(axis=0)
                idx = j.argmax(axis=0)
                cross_regret += float((best-j[idx[::-1],[0,1]]).mean())
                gap = j[p].max(axis=0)-j[~p].max(axis=0) if p.any() else np.full(2,-np.inf)
                positive,negative = bool((gap>=CLEAR).all()),bool(p.any() and (gap<=-CLEAR).all())
                counts.update(states=1,eligible=int(p.any()),first_pos=int(gap[0]>=CLEAR),second_pos=int(gap[1]>=CLEAR),
                              positive=int(positive),negative=int(negative))
                if len(set(kinds))>1:
                    order = np.sort(np.stack([j[kinds==k].max(axis=0) for k in sorted(set(kinds))]),axis=0)
                    both = np.all(order[-1]-order[-2]>=CLEAR)
                    counts["oracle_clear_both"]+=int(both)
                    counts["same_oracle_class"]+=int(both and kinds[idx[0]]==kinds[idx[1]])
                baseline = row["choices"]["r11"]
                for method,index in row["choices"].items():
                    hit = bool(p[index])
                    measures[method].update(true=int(positive and hit),false=int(negative and hit),
                        near_optimal=int(positive and hit and np.max(best-j[index])<=.005),protect=int(hit),
                        regret=float((best-j[index]).mean()),gain=float((j[index]-j[baseline]).mean()),
                        local_gain=float((u[index]-u[baseline]).mean()))
        for k in fields:
            counters[k].append(counts[k])
        for m in ARMS:
            for k in arrays[m]:
                value = measures[m][k]
                if k in ("regret","gain","local_gain"):
                    value /= counts["states"]
                arrays[m][k].append(value)
        cross.append(cross_regret/counts["states"])
    total = {k:int(sum(v)) for k,v in counters.items()}
    total["lineages_positive"] = int(np.count_nonzero(counters["positive"]))
    estimates = {}
    for m,vals in arrays.items():
        estimates[m] = {k:estimate(vals[k]) for k in ("regret","gain","local_gain")}
        estimates[m].update(protect=int(sum(vals["protect"])),true=int(sum(vals["true"])),false=int(sum(vals["false"])),
                    near_optimal=int(sum(vals["near_optimal"])),sensitivity=ratio(vals["true"],counters["positive"]),
                    false_rate=ratio(vals["false"],counters["negative"]))
    def paired(key,denom):
        return ratio(np.array(arrays[PRIMARY][key])-arrays["j_natural"][key],counters[denom])
    return dict(counts=total,arms=estimates,delta_sensitivity=paired("true","positive"),delta_false_rate=paired("false","negative"),
                opposite_future_oracle_regret=estimate(cross),lineage_counts=counters)


def panel_summary(panel):
    groups = groups_for(panel)
    v = vectors(groups,ARMS,"matched")
    table = {m:{k:estimate(s) for k,s in metrics.items()} for m,metrics in v.items()}
    contrasts = {m:{k:estimate(s-v[m][k]) for k,s in v[PRIMARY].items()} for m in ARMS if m!=PRIMARY}
    def contrast(a,b):
        return {k:v[a][k]-v[b][k] for k in v[a]}
    jn_un,je_ue = contrast("j_natural","u_natural"),contrast(PRIMARY,"u_enriched")
    ue_un,je_jn = contrast("u_enriched","u_natural"),contrast(PRIMARY,"j_natural")
    effects = {label:{k:estimate(a) for k,a in arr.items()} for label,arr in (
        ("objective_natural",jn_un),("objective_enriched",je_ue),("enrichment_u",ue_un),("enrichment_j",je_jn),
        ("objective",{k:(jn_un[k]+je_ue[k])/2 for k in jn_un}),
        ("enrichment",{k:(ue_un[k]+je_jn[k])/2 for k in ue_un}),
        ("interaction",{k:je_ue[k]-jn_un[k] for k in jn_un}))}
    counts = {}
    for m in ARMS:
        rows = [s for g in groups for r in g for s in r["matched"][m]["rows"]]
        counts[m] = dict(visits=len(rows),actions=dict(Counter(s["action"] for s in rows)),
                         avoid=sum(s["avoid"] for s in rows),available=sum((s["available"] or 0.)>=.90 for s in rows))
    ref = contrasts["r11"]
    guards = {k:ref[k]["ci"][0]>=-.02 for k in ("transfer","retention","acquire")}
    guards["avoidable"] = ref["avoidable"]["ci"][1]<=.02
    j = ref["J"]
    adoption = j["mean"]>=.005 and j["ci"][0]>0 and contrasts["r12"]["J"]["ci"][0]>=-.005 and all(guards.values())
    target = effects["objective"]["J"]
    result = dict(table=table,contrasts=contrasts,factorial=effects,counts=counts,guards=guards,
                  adopt=adoption,objective=target["mean"]>=.0025 and target["ci"][0]>0)
    result["construction_price"] = {str(p):{m:estimate(v[PRIMARY]["quality"]-v[m]["quality"]-p*(v[PRIMARY]["grow"]-v[m]["grow"]))
                                         for m in ("r11","r12","j_natural")} for p in (0.,.015,.03)}
    if panel in MAIN_PANELS:
        diag = diagnostics(groups)
        result["diagnostic"] = diag
        ct,ds,df = diag["counts"],diag["delta_sensitivity"],diag["delta_false_rate"]
        power = ct["positive"]>=24 and ct["lineages_positive"]>=8
        result["protection_power"] = bool(power)
        result["protection"] = bool(power and ds["ci"] is not None and ds["mean"]>=.05 and ds["ci"][0]>0 and
                 df["ci"] is not None and df["ci"][1]<=.02 and contrasts["j_natural"]["J"]["ci"][0]>=-.005)
        own = vectors(groups,AUTO,"autonomous")
        result["autonomous"] = {m:{k:estimate(val) for k,val in z.items()} for m,z in own.items()}
        result["autonomous_delta"] = {m:{k:estimate(val-own[m][k]) for k,val in own[PRIMARY].items()} for m in AUTO if m!=PRIMARY}
        capacity = {}
        for c in CAPS:
            subgroup = [[r for r in g if r["capacity"]==c] for g in groups]
            subset = vectors(subgroup,("r11","r12",PRIMARY),"matched")
            capacity[str(c)] = {m:{k:estimate(subset[m][k]) for k in ("J","retention","transfer","adapt","grow")} for m in subset}
        result["capacity"] = capacity
    return result


def summarize():
    panels = {panel:panel_summary(panel) for panel in PANELS}
    criteria = {k:all(panels[p][k] for p in MAIN_PANELS) for k in ("adopt","objective","protection","protection_power")}
    save_json(ART/"summary.json",dict(panels=panels,criteria=criteria,external_readers=EVAL_IDS,
              configuration=load_json(ART/"selection.json")["configuration"],bootstrap_lineages=20000))
