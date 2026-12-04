"""Score sealed commitments and quantify the marginal value of another paid query batch."""
from collections import Counter
from paired_spend import assert_equal_spend

import numpy as np

from active_r10 import LabelOracle
from arena_r11 import ART, CAPACITIES, LEVELS, REGIMES, banks_for, cohort, design, environment, outside, roles
from decision_r11 import QuerySession
from learn_r11 import CORE, action_utility
from neurodev_galaxy2.durability import load_json, save_json
from organism import Action, Organism
from stats_r8 import ci
from stop_r11 import ARMS, StoppingController, score
from streams import EVAL_IDS
from triads_r11 import summarize as triad_results


def filename(rid,reg,order,cap):
    return f"{rid}_{reg}_{order}_{cap}.json"


def score_worker(rid):
    policy = StoppingController.load()
    selected = policy.config["candidate"]
    banks = banks_for(rid,roles("AB",(*CORE,"judge","advisor")))
    for reg in REGIMES:
        for order in (0,1):
            judge = outside(rid,order,"EVAL",reg,banks,"judge")
            advisor = outside(rid,order,"EVAL",reg,banks,"advisor",256)
            origins = design(rid,order,"EVAL",reg)[2]
            env = environment(rid,order,"EVAL",reg,banks)
            for cap in CAPACITIES:
                name = filename(rid,reg,order,cap)
                path = ART/"scores"/name
                if path.exists():
                    load_json(path)
                    continue
                sealed = load_json(ART/"decisions"/name)
                arms = dict(sealed["arms"],yoked=load_json(ART/"yoked"/name)["track"])
                result = {m:score(track,judge,origins,advisor) for m,track in arms.items()}
                # Detached twins can reveal a suffix. Future labels never go back to the live organism.
                before = Organism(cap,"dynamic")
                forks = []
                for t,(v,s) in enumerate(zip(env,arms[selected]["stages"],strict=True)):
                    e = v.stream
                    session = QuerySession(policy.acquisition,before,t,e.task,e.memory,v.pool_x,LabelOracle(v.pool_y).request)
                    actions = []
                    for k in LEVELS:
                        session.advance(k)
                        actions.append(session.assess().action)
                    spent = len(s["indices"])
                    assert s["indices"]==session.support.indices[:spent] and actions[LEVELS.index(spent)]==Action(**s["action"])
                    values = {a:action_utility(before,a,e,t,judge) for a in dict.fromkeys(actions)}
                    forks.append(dict(spent=spent,values=[values[a] for a in actions],
                                      same_full=actions[LEVELS.index(spent)]==actions[-1],changed_8_16=actions[0]!=actions[-1]))
                    before = Organism.restore(s["post"])
                save_json(path,dict(stream=sealed["stream"],arms=result,forks=forks))
    return rid


def guard(delta):
    return dict(transfer=delta["transfer"]["ci"][0]>=-.02,retention=delta["retention"]["ci"][0]>=-.02,
                acquisition=delta["acquire"]["ci"][0]>=-.02,avoidable=delta["avoidable"]["ci"][1]<=.02)


def inference():
    choice = load_json(ART/"selection.json")
    candidate,best_fixed = choice["candidate"],choice["best_fixed"]
    results = {}
    for reg in REGIMES:
        by_reader = [[load_json(ART/"scores"/filename(rid,reg,o,c)) for o in (0,1) for c in CAPACITIES] for rid in EVAL_IDS]
        table,vectors,counts,by_cap,savings_type = {},{},{},{},{}
        for m in ARMS:
            keys = by_reader[0][0]["arms"][m]["metrics"]
            vectors[m] = {k:np.array([np.mean([r["arms"][m]["metrics"][k] for r in group]) for group in by_reader]) for k in keys}
            table[m] = {k:ci(values) for k,values in vectors[m].items()}
            by_cap[m] = {str(c):{k:ci([np.mean([r["arms"][m]["metrics"][k] for r in group[c-1::2]]) for group in by_reader])
                         for k in ("labels","transfer","retention","net")} for c in CAPACITIES}
            rows = [r for group in by_reader for tr in group for r in tr["arms"][m]["rows"]]
            counts[m] = dict(budgets=dict(Counter(str(x["labels"]) for x in rows)),growth=sum(x["built"] for x in rows),
                             available=sum(x["available_before"] is not None and x["available_before"]>=.9 for x in rows),
                             avoidable=sum(x["avoidable_growth"] for x in rows),encounters=len(rows))
            savings_type[m] = {key:float(np.mean([x["labels"] for x in rows if filt(x)])) for key,filt in (
                               ("transfer",lambda x:x["alias"]),("novel",lambda x:x["first"] and not x["alias"]),
                               ("repeated",lambda x:not x["first"]))}
        assert_equal_spend(by_reader,candidate)
        pairs = {(candidate,b) for b in ARMS if b!=candidate}
        pairs |= {(a,"fixed16") for a in ARMS if a!="fixed16"}|{("fixed8","coverage8"),("fixed16","coverage16"),("confidence","fixed8")}
        contrasts = {a+"-"+b:{k:ci(values-vectors[b][k]) for k,values in vectors[a].items()} for a,b in sorted(pairs)}
        full = contrasts[candidate+"-fixed16"]
        quality = guard(full)
        saved = table[candidate]["savings"]
        efficiency = all(quality.values()) and saved["mean"]>=.25 and saved["ci"][0]>=.20
        allocation = {b:contrasts[candidate+"-"+b]["net"]["mean"]>=.0025 and
                      contrasts[candidate+"-"+b]["net"]["ci"][0]>0 for b in {best_fixed,"yoked"}}
        forks = [v for group in by_reader for r in group for v in r["forks"]]
        detail = {}
        for n in LEVELS:
            items = [f for f in forks if f["spent"]==n]
            positive = [f for f in items if f["values"][2]-f["values"][0]>=.02]
            detail[str(n)] = dict(n=len(items),helpful_full_vs_eight=len(positive),
                        harmful_full_vs_eight=sum(f["values"][0]-f["values"][2]>=.02 for f in items),
                        paid_but_same_as_eight=sum(not f["changed_8_16"] for f in items),
                        differs_from_full=sum(not f["same_full"] for f in items))
        delta_fork = ci([np.mean([f["values"][LEVELS.index(f["spent"])]-f["values"][2] for r in group for f in r["forks"]])
                         for group in by_reader])
        results[reg] = dict(table=table,contrasts=contrasts,by_capacity=by_cap,counts=counts,labels_by_encounter=savings_type,
                guards=quality,efficient=bool(efficiency),allocation=allocation,specific=bool(efficiency and all(allocation.values())),
                forks=detail,same_state_utility_vs_full=delta_fork)
    return dict(candidate=candidate,best_fixed=best_fixed,panels=results,
                operational=all(results[r]["efficient"] for r in ("main","replica")),
                added_value=all(results[r]["specific"] for r in ("main","replica")))


def summarize():
    save_json(ART/"summary.json",dict(campaign=inference(),three_branches=triad_results(),
                                      independent_readers=EVAL_IDS,bootstraps=20000))
