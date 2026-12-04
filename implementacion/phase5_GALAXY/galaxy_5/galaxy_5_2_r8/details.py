from collections import defaultdict
import numpy as np
from neurodev_galaxy2.durability import load_json,save_json
from stats_r8 import ci
from streams import ART,ROOT,EVAL_IDS


def main():
    groups=defaultdict(lambda:defaultdict(list))
    for rid in EVAL_IDS:
        for order in (0,1):
            for cap in (1,2):
                row=load_json(ART/"scores"/f"{rid}_{order}_{cap}.json")
                for method in ("dynamic","fixed"):
                    stages=row["arms"][method]["stages"]
                    families={s["task"]:s["family"] for s in stages}
                    for i,s in enumerate(stages):
                        if i:
                            old=[v for t,v in s["scores"].items() if int(t)!=s["task"]]
                            groups[f"{method}_step_{i+1}"][rid].append(np.mean(old))
                        if s["first"] and s["known_rule"]:
                            groups[f"{method}_transfer_{s['family']}"][rid].append(s["preupdate"])
                    last=stages[-1]
                    for domain in ("G","S","M"):
                        v=[a for t,a in last["scores"].items() if int(t)!=last["task"] and families[int(t)]==domain]
                        groups[f"{method}_terminal_{domain}"][rid].append(np.mean(v))
    result={k:ci([np.mean(by[r]) for r in EVAL_IDS]) for k,by in groups.items()}
    save_json(ROOT/"analysis"/"details.json",result)


if __name__=="__main__":
    main()
