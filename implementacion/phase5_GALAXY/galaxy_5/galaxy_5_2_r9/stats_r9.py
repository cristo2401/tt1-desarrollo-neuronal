from collections import Counter
import numpy as np

from arena_r9 import ART,CAPS,EVAL_IDS,REGIMES
from neurodev_galaxy2.durability import load_json,save_json
from stats_r8 import ci


def summarize():
    selection=load_json(ART/"choice.json")
    champion,simple=selection["metric"],selection["simple"]
    result={}
    for regime in REGIMES:
        records=[load_json(ART/"scores"/f"{rid}_{regime}_{o}_{k}.json") for rid in EVAL_IDS for o in range(2) for k in CAPS]
        names=sorted(records[0]["arms"])
        assert all(sorted(r["arms"])==names for r in records)
        table,contrasts,opportunities,shadow={},{},{},{}
        vectors={}
        for name in names:
            keys=records[0]["arms"][name]["metrics"]
            vectors[name]={k:np.array([np.mean([r["arms"][name]["metrics"][k] for r in records if r["id"]==rid])
                                       for rid in EVAL_IDS]) for k in keys}
            table[name]={k:ci(v) for k,v in vectors[name].items()}
            visits=[s for r in records for s in r["arms"][name]["rows"]]
            aliases=[s for s in visits if s["alias"]]
            available=[s for s in aliases if s["best_existing"] is not None and s["best_existing"]>=.90]
            missed=[s for s in available if s["pre"]<.90]
            novel=[s for s in visits if s["first"] and not s["alias"] and s["best_existing"] is not None and s["best_existing"]<.90]
            opportunities[name]=dict(aliases=len(aliases),available=len(available),miss=len(missed),
                neutral_on_miss=sum(s["choice"]=="neutral" for s in missed),low_options_novel=len(novel),
                reuse_low_novel=sum(s["choice"]=="existing" for s in novel),
                actions=dict(Counter(s["op"] for s in visits)),twelve_low_novel=float(np.mean([s["learned"] for s in novel])) if novel else None)
            shadow_keys=sorted({k for s in aliases for k in s["shadow"]})
            if shadow_keys:
                report={}
                for key in shadow_keys:
                    groups=[[s for r in records if r["id"]==rid for s in r["arms"][name]["rows"] if s["alias"] and key in s["shadow"]] for rid in EVAL_IDS]
                    groups=[g for g in groups if g]
                    report[key]=dict(score=ci([np.mean([s["shadow"][key] for s in g]) for g in groups]),
                        delta=ci([np.mean([s["shadow"][key]-s["pre"] for s in g]) for g in groups]))
                shadow[name]=report
        pairs=[(champion,n) for n in names if n!=champion]+[("arrival","delayed"),("direct","r8_menu"),("r8_menu","r8_four"),
                                                              ("arrival","r8_menu"),(simple,"r8_menu")]
        for a,b in pairs:
            if a==b:
                continue
            contrasts[a+"-"+b]={k:ci(v-vectors[b][k]) for k,v in vectors[a].items()}
        by_cap={}
        for k in CAPS:
            part=[r for r in records if r["cap"]==k]
            by_cap[str(k)]={n:{metric:ci([np.mean([r["arms"][n]["metrics"][metric] for r in part if r["id"]==rid])
                                           for rid in EVAL_IDS]) for metric in ("transfer","retention")} for n in names}
        result[regime]=dict(arms=table,contrasts=contrasts,opportunities=opportunities,interventions=shadow,by_cap=by_cap)
    primary=result["iid"]["contrasts"]
    def gate(comp,benefit):
        v=primary[champion+"-"+comp]
        return dict(transfer=v["transfer"]["mean"]>=benefit and v["transfer"]["ci"][0]>0,
                    retention=v["retention"]["ci"][0]>=-.02,acquisition=v["acquire"]["ci"][0]>=-.02)
    operational,specific=gate("r8_menu",.03),gate(simple,.01)
    save_json(ART/"summary.json",dict(results=result,metric=champion,simple=simple,fixed=selection["fixed"],
          operational=operational,incremental=specific,operational_pass=all(operational.values()),
          incremental_pass=all(operational.values()) and all(specific.values()),independent_lineages=len(EVAL_IDS)))
