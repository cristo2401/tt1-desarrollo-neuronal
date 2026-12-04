import numpy as np

from channels import ARMS, OUT, SHOTS
from fit import cohort
from neurodev_galaxy2.durability import load_json, save_json
from stats import interval


def paired(rows,field,left,right):
    return interval([field(r["arms"][left])-field(r["arms"][right]) for r in rows])


def summarize():
    out={}
    for name in ("fresh","inherited"):
        rows=[r for p in sorted((OUT/"test").glob(name+"_*.json")) for r in load_json(p)["rows"]]
        assert [r["id"] for r in rows]==cohort(name)
        cells=rows[0]["arms"]["native"]["zero"]
        def accuracy(key):
            return lambda arm:arm["zero"][key]/1024
        primary=paired(rows,accuracy("joint_2"),"shared","native")
        familiar=paired(rows,accuracy("known_2"),"shared","native")
        means={k:{arm:float(np.mean([accuracy(k)(r["arms"][arm]) for r in rows])) for arm in ARMS} for k in cells}
        shots={}
        perm={}
        shadow={}
        for arm in ARMS:
            runs=[r["arms"][arm] for r in rows]
            shots[arm]={k:{str(b):float(np.mean([v["shots"][k][str(b)]/1024 for v in runs])) for b in SHOTS}
                        for k in ("joint_2","known_2")}
            perm[arm]={k:dict(accuracy=float(np.mean([v["permutation"][k]["correct"]/1024 for v in runs])),
                              changed=sum(v["permutation"][k]["changed"] for v in runs),
                              max_logit_delta=max(v["permutation"][k]["max_logit_delta"] for v in runs))
                       for k in ("known","rotate")}
            if "cue_weight" in runs[0]:
                shadow[arm]=float(np.mean([v["cue_weight"] for v in runs]))
        retention={}
        for task in ("A","SET"):
            for r in rows:
                assert all(r["arms"][arm]["retention"][task]==r["arms"]["native"]["retention"][task] for arm in ARMS)
            retention[task]=float(np.mean([r["arms"]["native"]["retention"][task][0]/r["arms"]["native"]["retention"][task][1] for r in rows]))
        adopt=(primary["mean"]>=.05 and primary["ci"][0]>0 and means["joint_2"]["shared"]>=.75 and familiar["ci"][0]>=-.02)
        out[name]=dict(n=len(rows),primary=primary,familiar=familiar,means=means,shots=shots,permutations=perm,retention=retention,
                adopt=bool(adopt),cue_weight=shadow,beats_uniform=paired(rows,accuracy("joint_2"),"shared","uniform"),
                wins=sum(accuracy("joint_2")(r["arms"]["shared"])>accuracy("joint_2")(r["arms"]["native"]) for r in rows),
                oracle={k:float(np.mean([r["oracle"][k]/1024 for r in rows])) for k in cells})
    save_json(OUT/"summary.json",out)
    print("Resultado primario",out["fresh"]["primary"],"adopción",out["fresh"]["adopt"],flush=True)
