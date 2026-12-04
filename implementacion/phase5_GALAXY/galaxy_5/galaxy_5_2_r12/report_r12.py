"""Prospective criteria, paired lineage intervals, and useful-action analysis."""
from collections import Counter
from functools import lru_cache

import numpy as np

from development import Plan
from neurodev_galaxy2.durability import load_json, save_json
from trajectory_r12 import EVAL_ARMS
from world_r12 import ART, CAPS, EVAL_IDS, PANELS

CLASSES = ("reuse","adapt","grow")


@lru_cache(maxsize=3)
def draws(n):
    return np.random.default_rng(581801).integers(0,n,(20000,n))


def estimate(v):
    v = np.asarray(v,dtype=float)
    if len(v)!=len(EVAL_IDS) or not np.isfinite(v).all():
        raise ValueError("estimates require every external lineage")
    q = np.quantile(v[draws(len(v))].mean(axis=1),[.025,.975])
    return dict(mean=float(v.mean()),ci=q.tolist(),n=len(v))


def stem(rid,panel,order,cap):
    return f"{rid}_{panel}_{order}_{cap}.json"


def guards(delta):
    return all(delta[k]["ci"][0]>=-.02 for k in ("transfer","retention","acquire")) and delta["avoidable"]["ci"][1]<=.02


def panel_results(panel, simple):
    by_reader = [[load_json(ART/"scores"/stem(rid,panel,o,c)) for o in (0,1) for c in CAPS] for rid in EVAL_IDS]
    names = EVAL_ARMS
    def collect(source,methods):
        vectors = {}
        for m in methods:
            keys = by_reader[0][0][source][m]["metrics"]
            vectors[m] = {k:np.array([np.mean([r[source][m]["metrics"][k] for r in group]) for group in by_reader]) for k in keys}
        return vectors
    vectors = collect("matched",names)
    table = {m:{k:estimate(v) for k,v in by_met.items()} for m,by_met in vectors.items()}
    contrasts = {m:{k:estimate(v-vectors[m][k]) for k,v in vectors["long"].items()} for m in names if m!="long"}
    counts = {}
    for m in names:
        rows = [s for group in by_reader for r in group for s in r["matched"][m]["rows"]]
        counts[m] = dict(actions=dict(Counter(r["action"] for r in rows)),encounters=len(rows),
                         available=sum((r["available"] or 0)>=.9 for r in rows),avoidable=sum(r["avoid"] for r in rows))
    g = contrasts["r11"]
    def wins(ref,margin):
        d = contrasts[ref]["J"]
        return d["mean"]>=margin and d["ci"][0]>0
    criteria = dict(principal=bool(wins("r11",.005) and guards(g)),guard=guards(g),
                    simple=bool(wins(simple,.0025)),horizon=bool(wins("short",.0025)),
                    protection=bool(wins("no_protect",.0025)),matched_horizon=bool(wins("short_matched",.0025)))
    price = {str(p):{m:estimate(vectors["long"]["quality"]-vectors[m]["quality"]-p*(vectors["long"]["grow"]-vectors[m]["grow"]))
              for m in ("r11","strict","short","no_protect")} for p in (0.,.015,.03)}
    result = dict(table=table,contrasts=contrasts,counts=counts,criteria=criteria,prices=price)
    if panel in ("main","replica"):
        own = collect("autonomous",("r11","long"))
        result["autonomous"] = {m:{k:estimate(v) for k,v in items.items()} for m,items in own.items()}
        result["autonomous_delta"] = {k:estimate(v-own["r11"][k]) for k,v in own["long"].items()}
        result["capacity"] = {str(c):{m:{k:estimate([np.mean([r["matched"][m]["metrics"][k] for r in group[(c-1)::2]]) for group in by_reader])
                             for k in ("J","early","transfer","retention","acquire","grow","adapt")} for m in ("r11","long")} for c in CAPS}
    return result


def analyze_forks(groups):
    per_reader = []
    wins = Counter()
    captures = Counter()
    actions = Counter()
    single = ambiguous = full_horizon = 0
    lost = {m:[] for m in EVAL_ARMS}
    for group in groups:
        lineage = {m:[] for m in EVAL_ARMS}
        for row in group:
            plans = [Plan.unpack(x) for x in row["plans"]]
            y = np.array(row["outcomes"])
            truth = y[:,-1]
            by_kind = sorted(((float(max(truth[i] for i,p in enumerate(plans) if p.kind==k)),k)
                             for k in CLASSES if any(p.kind==k for p in plans)),reverse=True)
            chosen = plans[row["choices"]["long"]].kind
            actions[chosen] += 1
            if len(by_kind)==1:
                single += 1
            elif by_kind[0][0]-by_kind[1][0]>=.01:
                key = by_kind[0][1]
                wins[key] += 1
                captures[key] += int(chosen==key)
            else:
                ambiguous += 1
            full_horizon += int(row.get("horizon",2)==2)
            for m in EVAL_ARMS:
                lineage[m].append(float(truth.max()-truth[row["choices"][m]]))
        if not group:
            raise ValueError("empty external forking stratum")
        for m in EVAL_ARMS:
            lost[m].append(np.mean(lineage[m]))
        per_reader.append(len(group))
    return dict(states=sum(per_reader),full_horizon=full_horizon,clear_best=dict(wins),chosen_when_clear=dict(captures),
                single=single,ambiguous=ambiguous,choices=dict(actions),
                oracle_regret={m:estimate(v) for m,v in lost.items()},
                advantage_vs={m:estimate(np.asarray(v)-lost["long"]) for m,v in lost.items() if m!="long"})


def diagnose():
    life = {}
    for p in ("main","replica"):
        groups = [[v for cap in CAPS for v in load_json(ART/"scores"/stem(r,p,0,cap))["forks"]] for r in EVAL_IDS]
        life[p] = analyze_forks(groups)
    groups = [load_json(ART/"fixture_scores"/(r+".json"))["rows"] for r in EVAL_IDS]
    trial = {}
    for count in (1,3):
        trial[str(count)] = {}
        for label in ("known","near","far"):
            def eligible(row):
                j = row["j"]
                return row["count"]==count and ("known" if j<count else "near" if j==3 else "far")==label
            data = [[r for r in g if eligible(r)] for g in groups]
            z = analyze_forks(data)
            z["strict_novel"] = estimate([np.mean([r["novel"] for r in g]) for g in data])
            z["mean_best_existing"] = estimate([np.mean([max(r["stored_accuracy"]) for r in g]) for g in data])
            z["by_method"] = {}
            for m in EVAL_ARMS:
                payload = []
                for group in data:
                    chosen = [Plan.unpack(r["plans"][r["choices"][m]]) for r in group]
                    measures = dict(grow=np.mean([p.kind=="grow" for p in chosen]),adapt=np.mean([p.kind=="adapt" for p in chosen]),
                                    utility=np.mean([r["outcomes"][r["choices"][m]][-1] for r in group]))
                    if label=="known":
                        measures["correct_source"] = np.mean([p.kind!="grow" and p.action.source==r["j"] for p,r in zip(chosen,group,strict=True)])
                    payload.append(measures)
                z["by_method"][m] = {k:estimate([r[k] for r in payload]) for k in payload[0]}
            trial[str(count)][label] = z
    return dict(lifecycle=life,fixtures=trial)


def summarize():
    selection = load_json(ART/"selection.json")
    panels = {p:panel_results(p,selection["simple"]) for p in PANELS}
    criteria = {k:all(panels[p]["criteria"][k] for p in ("main","replica")) for k in panels["main"]["criteria"]}
    save_json(ART/"summary.json",dict(selection=selection,panels=panels,criteria=criteria,diagnostics=diagnose(),
                                     lineages=len(EVAL_IDS),interval="20,000 paired lineage bootstrap replications"))
