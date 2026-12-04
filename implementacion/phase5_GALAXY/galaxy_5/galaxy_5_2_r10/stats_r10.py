"""Paired inference with the reader lineage as the resampling unit."""
import numpy as np

from active_r10 import METHODS
from arena_r10 import ART, REGIMES
from neurodev_galaxy2.durability import load_json, save_json
from pairs_r10 import PREFIX
from stats_r8 import ci
from streams import EVAL_IDS


def gate(contrast, threshold):
    transfer = contrast["transfer"]
    return dict(transfer=transfer["mean"]>=threshold and transfer["ci"][0]>0,
                retention=contrast["retention"]["ci"][0]>=-.02,
                acquire=contrast["acquire"]["ci"][0]>=-.02)


def campaign():
    pick = load_json(ART/"selection.json")["candidate"]
    comparisons = {(a,b) for a in ("coverage","direct_pair","prototype","learned")
                   for b in ("uniform","coverage","direct_pair","placebo") if a!=b}
    comparisons.add(("learned","prototype"))
    output = {}
    for reg in REGIMES:
        by_reader = [[load_json(ART/"scores"/f"{rid}_{reg}_{o}_{k}.json")["arms"]
                      for o in (0,1) for k in (1,2)] for rid in EVAL_IDS]
        keys = by_reader[0][0]["uniform"]["metrics"]
        vectors = {m:{k:np.array([np.mean([r[m]["metrics"][k] for r in group]) for group in by_reader])
                      for k in keys} for m in METHODS}
        table = {m:{k:ci(v) for k,v in metrics.items()} for m,metrics in vectors.items()}
        contrasts = {a+"-"+b:{k:ci(vectors[a][k]-vectors[b][k]) for k in keys}
                     for a,b in sorted(comparisons)}
        same_state, opportunities, by_capacity = {}, {}, {}
        for m in METHODS:
            visits = [r[m]["rows"] for group in by_reader for r in group]
            aliases = [s for rows in visits for s in rows if s["alias"]]
            available = [s for s in aliases if s["opportunity"] is not None and s["opportunity"]>=.9]
            opportunities[m] = dict(total=len(aliases),available=len(available),
                                     missed=sum(s["pre"]<.9 for s in available),
                                     grew_when_missed=sum(s["built"] and s["pre"]<.9 for s in available))
            if m!="uniform":
                same_state[m] = ci([np.mean([s["shadow"][m]-s["pre"] for r in group
                                            for s in r["uniform"]["rows"] if s["alias"]]) for group in by_reader])
            by_capacity[m] = {str(cap):{k:ci([np.mean([r[m]["metrics"][k] for r in group[cap-1::2]])
                                              for group in by_reader]) for k in ("transfer","retention")}
                              for cap in (1,2)}
        gates = {ref:gate(contrasts[pick+"-"+ref],bar) for ref,bar in (("uniform",.02),("coverage",.01))}
        output[reg] = dict(table=table,contrasts=contrasts,same_state=same_state,opportunities=opportunities,
                           by_capacity=by_capacity,criteria=gates)
    passed = {reg:all(all(c.values()) for c in output[reg]["criteria"].values()) for reg in ("primary","replica")}
    return dict(candidate=pick,conditions=output,passed=passed,adopt=all(passed.values()))


def pair_results():
    files = [load_json(ART/"pairs"/(rid+".json"))["pairs"] for rid in EVAL_IDS]
    pick = load_json(ART/"selection.json")["candidate"]
    result = {}
    for distance,mode in ((1,"uniform"),(1,"skew"),(1,"missing"),(4,"uniform"),(4,"skew")):
        groups = [[p for p in group if p["distance"]==distance and p["mode"]==mode] for group in files]
        all_pairs = [p for group in groups for p in group]
        table, differences = {}, {}
        for i,n in enumerate(PREFIX):
            values = {m:np.array([np.mean([p["methods"][m]["both"][i] for p in group]) for group in groups]) for m in METHODS}
            table[str(n)] = {m:dict(both=ci(v),informative=int(sum(p["methods"][m]["informative"][i] for p in all_pairs)),
                                   correct=int(sum(p["methods"][m]["both"][i] for p in all_pairs))) for m,v in values.items()}
            differences[str(n)] = {m+"-"+ref:ci(values[m]-values[ref]) for m in ("coverage","prototype","learned","direct_pair")
                                  for ref in ("uniform","coverage") if m!=ref}
        result[f"{distance}_{mode}"] = dict(table=table,contrasts=differences,total=len(all_pairs),
                                            competent=sum(min(p["competence"])>=.90 for p in all_pairs),
                                            pool_missing=sum(p["pool_informative"]==0 for p in all_pairs))
    main = result["1_uniform"]["contrasts"]["16"]
    gates = {ref:main[pick+"-"+ref]["mean"]>=bar and main[pick+"-"+ref]["ci"][0]>0
             for ref,bar in (("uniform",.05),("coverage",.01))}
    return dict(results=result,criteria=gates)


def summarize():
    save_json(ART/"summary.json",dict(campaign=campaign(),two_branches=pair_results(),
                                       lineages=EVAL_IDS,bootstraps=20000))
