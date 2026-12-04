from pathlib import Path

import numpy as np
import torch

import campaign_r8 as c
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from organism import Organism,Action,fit_visit,grade
from stats_r8 import ci
from streams import ART,BUDGETS,EVAL_IDS,ROOT,ancestry,encode_group,encounters,load_banks,panels,task_plan

OUT=ROOT/"analysis"/"diagnostic"


def investigate(rid):
    path=OUT/f"{rid}.json"
    if path.exists():
        load_json(path)
        return rid
    feature_banks=load_banks(rid,c.PUBLIC)
    # Independent caches for this secondary assay are stored outside the primary result.
    from neurodev_galaxy2.durability import load_checkpoint
    banks={}
    for role in ("diag_choose","diag_test"):
        data=load_checkpoint(OUT/"sensors"/role/f"{rid}.json",device=torch.device("cpu"))
        banks[role]={k:data[k].numpy() for k in ("G","S")}
    rows=[]
    for order in (0,1):
        st=encounters(rid,order,"EVAL",feature_banks)
        _,specs,rules=task_plan(rid,order,"EVAL")
        select=panels(rid,order,"EVAL",banks["diag_choose"],"diag_choose",256)
        outside=panels(rid,order,"EVAL",banks["diag_test"],"diag_test",512)
        for cap in BUDGETS:
            trace=load_json(ART/"external_traces"/f"{rid}_{order}_{cap}.json")
            for method in ("dynamic","fixed"):
                seen_rules=set()
                for t,(s,e) in enumerate(zip(trace["arms"][method]["stages"],st,strict=True)):
                    m=Organism.restore(s["before"])
                    if e.task not in m.routes and rules[e.task] in seen_rules:
                        actual=Action(**s["action"])
                        candidates=m.actions()
                        def branch(a):
                            v=m.clone()
                            v.apply(a,e.task,t)
                            return v
                        def score(v,obs):
                            return grade(v,obs,[e.task])[e.task], float(np.mean(list(grade(v,obs,sorted(m.routes)).values())))
                        ranks=[(*score(branch(a),select),int(a==actual)) for a in candidates]
                        alternative=candidates[max(range(len(candidates)),key=ranks.__getitem__)]
                        items={}
                        for key,a in (("chosen",actual),("reference",alternative)):
                            v=branch(a)
                            now,old=score(v,outside)
                            fit_visit(v,e)
                            post,keep=score(v,outside)
                            items[key]=dict(now=now,old=old,post=post,keep=keep,op=a.op,source=a.source)
                        rows.append(dict(method=method,order=order,cap=cap,step=t,family=specs[e.task][0],**items))
                    seen_rules.add(rules[e.task])
    save_json(path,dict(rows=rows))
    return rid


def summarize():
    result={}
    for target,caps in (("tight",(1,2)),("1",(1,)),("2",(2,)),("4",(4,))):
        block={}
        for method in ("dynamic","fixed"):
            stats={k:[] for k in ("selected","feasible","gap","retention_tradeoff")}
            count=available=missed=grows=0
            for rid in EVAL_IDS:
                rr=[row for row in load_json(OUT/f"{rid}.json")["rows"] if row["method"]==method and row["cap"] in caps]
                stats["selected"].append(np.mean([r["chosen"]["now"] for r in rr]))
                stats["feasible"].append(np.mean([r["reference"]["now"] for r in rr]))
                stats["gap"].append(np.mean([r["reference"]["now"]-r["chosen"]["now"] for r in rr]))
                stats["retention_tradeoff"].append(np.mean([r["reference"]["keep"]-r["chosen"]["keep"] for r in rr]))
                for r in rr:
                    count+=1
                    ok=r["reference"]["now"]>=.90
                    available+=int(ok)
                    missed+=int(ok and r["chosen"]["now"]<.90)
                    grows+=int(ok and r["chosen"]["now"]<.90 and r["chosen"]["op"] in ("grow","reset","wake_reset"))
            block[method]={k:ci(s) for k,s in stats.items()}|dict(n=count,available=available,missed=missed,new_in_missed=grows)
        result[target]=block
    save_json(OUT/"summary.json",result)


def main():
    import streams
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with worker_lock(OUT/".lock"):
        c.verify(load_json(ART/"complete.json")["files"])
        lib,sel=ancestry()
        c.seal(OUT/"protocol.json",[ROOT/"DIAGNOSTIC.md",ROOT/"diagnose_r8.py",ART/"complete.json"])
        # encode_group discovers the destination via streams.cache_path. Supply a local destination
        # without regenerating or modifying any primary cache, including on recovery.
        canonical=streams.cache_path
        try:
            streams.cache_path=lambda rid,role: OUT/"sensors"/role/f"{rid}.json"
            for g in range(6):
                encode_group("fresh",g,lib,sel,("diag_choose","diag_test"),"cuda" if torch.cuda.is_available() else "cpu")
        finally:
            streams.cache_path=canonical
        c.parallel(investigate,EVAL_IDS)
        summarize()
        done=OUT/"complete.json"
        c.seal(done,[p for p in c.tree(OUT) if p!=done])


if __name__=="__main__":
    main()
