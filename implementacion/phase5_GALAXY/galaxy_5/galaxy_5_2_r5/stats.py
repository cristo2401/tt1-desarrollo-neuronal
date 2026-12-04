import numpy as np

from arena import ARMS, DOMAINS, OUT, recipients
from neurodev_galaxy2.durability import load_json, save_json


def interval(v,alpha=.05):
    x=np.asarray(v,dtype=float)
    rng=np.random.default_rng(525005)
    boot=x[rng.integers(len(x),size=(20000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist())


def summarize():
    rows=[r for path in sorted((OUT/"test").glob("*.json")) for r in load_json(path)["rows"]]
    assert [r["id"] for r in rows]==recipients("eval")
    table={}
    controls={}
    for domain in DOMAINS:
        for delay in (1,2,4):
            key=f"{domain}_{delay}"
            table[key]={}
            for name in (*ARMS,"GRU"):
                reports=[r["cells"][key][name] for r in rows]
                assert all(v["n"]==1024 for v in reports)
                table[key][name]=float(np.mean([v["correct"]/v["n"] for v in reports]))
                if key=="joint_2":
                    controls[name]={k:float(np.mean([v[k]/v["n"] for v in reports]))
                                    for k in ("reset","swap","write","hold")}
            table[key]["oracle"]=float(np.mean([r["oracle"][key]/1024 for r in rows]))
    x=np.array([[r["cells"]["joint_2"][arm]["correct"]/1024 for arm in ARMS] for r in rows])
    b,w,g,c=x.T
    primary=interval(c-b)
    factor={k:interval(v,alpha=.05/3) for k,v in {
        "writer":((w-b)+(c-g))/2,"gate":((g-b)+(c-w))/2,"interaction":c-w-g+b}.items()}
    old={}
    for task in ("A","SET"):
        assert all(r["retention"][a][task]["exact"] for r in rows for a in ARMS)
        old[task]=float(np.mean([r["retention"]["original"][task]["correct"]/r["retention"]["original"][task]["n"] for r in rows]))
    costs=[load_json(p) for p in (OUT/"fits").glob("*/cost.json")]
    criterion=primary["mean"]>=.05 and primary["ci"][0]>0 and c.mean()>=.65
    data=dict(primary=primary,factorial=factor,means=table,controls=controls,retention=old,exact_retention=True,
              adopt=bool(criterion),wins=int((c>b).sum()),ties=int((c==b).sum()),losses=int((c<b).sum()),
              fits=sum(v["members"] for v in costs),updates=sum(v["updates"] for v in costs),
              presentations=sum(v["presentations"] for v in costs))
    save_json(OUT/"summary.json",data)
    print("Principal",primary,"adopción",data["adopt"],flush=True)
