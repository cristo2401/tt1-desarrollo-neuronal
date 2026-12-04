from collections import Counter
import numpy as np
import torch
import joblib

import campaign_r8 as c
from neurodev_galaxy2.durability import load_checkpoint,load_json,save_json,worker_lock
from organism import Organism,Action,fit_visit,grade
from policy_r8 import choose,public_features
from stats_r8 import ci
from streams import ART,BUDGETS,EVAL_IDS,ROOT,encounters,load_banks,panels,stream_hash

OUT=ROOT/"analysis"/"structure"
DIAG=ROOT/"analysis"/"diagnostic"
METRICS=("immediate","acquire","keep","terminal","hot","stored")


def worker(rid):
    file=OUT/f"{rid}.json"
    if file.exists():
        load_json(file)
        return rid
    banks=load_banks(rid,c.PUBLIC)
    cache=load_checkpoint(DIAG/"sensors"/"diag_test"/f"{rid}.json",device=torch.device("cpu"))
    bank={s:cache[s].numpy() for s in ("G","S")}
    policy=load_json(ART/"selection.json")["dynamic"]
    models=joblib.load(ART/"learners"/"controller.joblib")
    rows=[]
    for order in (0,1):
        stream=encounters(rid,order,"EVAL",banks)
        test=panels(rid,order,"EVAL",bank,"diag_test",512)
        for cap in BUDGETS:
            file_trace=load_json(ART/"external_traces"/f"{rid}_{order}_{cap}.json")
            assert stream_hash(stream)==file_trace["stream"]
            stages=file_trace["arms"]["dynamic"]["stages"]
            last=stages[-1]["task"]
            previous=sorted(set(test)-{last})
            original_final=Organism.restore(stages[-1]["post"])
            orig_terminal=np.mean(list(grade(original_final,test,previous).values()))
            for t,(stage,e) in enumerate(zip(stages,stream,strict=True)):
                a=Action(**stage["action"])
                m=Organism.restore(stage["before"])
                if not m.touched:
                    continue
                experiments=[]
                if a.op=="grow":
                    actions,x,rule=public_features(m,e,t)
                    value=rule if policy=="rule" else models[policy].predict(x)
                    assert actions[int(np.argmax(value))]==a
                    options=[i for i,action in enumerate(actions) if action.op in ("reuse","wake")]
                    if options:
                        experiments.append(("grow",actions[max(options,key=value.__getitem__)]))
                if a.remove=="prune":
                    experiments.append(("prune",Action(a.op,a.source,a.victim,"park")))
                if a.op=="reuse" and a.victim>=0:
                    experiments.append(("withdraw",Action("reuse",a.source)))
                for name,other in experiments:
                    assert other in m.actions()
                    v=m.clone()
                    old=sorted(set(m.routes)-{e.task})
                    assert old
                    v.apply(other,e.task,t)
                    actual_ready=Organism.restore(stage["ready"])
                    immediate=grade(actual_ready,test,[e.task])[e.task]-grade(v,test,[e.task])[e.task]
                    fit_visit(v,e)
                    real=Organism.restore(stage["post"])
                    acq=grade(real,test,[e.task])[e.task]-grade(v,test,[e.task])[e.task]
                    keep=np.mean(list(grade(real,test,old).values()))-np.mean(list(grade(v,test,old).values()))
                    hot=[]
                    stored=[]
                    for j in range(t,len(stages)):
                        if j>t:
                            later=stream[j]
                            act,_=choose(v,later,j,policy,models)
                            v.apply(act,later.task,j)
                            fit_visit(v,later)
                        v.check()
                        past=stages[j]["post"]
                        hot.append(len(past["live"])-len(v.live))
                        stored.append(len(past["live"])+len(past["cold"])-len(v.touched))
                    terminal=orig_terminal-np.mean(list(grade(v,test,previous).values()))
                    rows.append(dict(cap=cap,order=order,step=t,intervention=name,alternative=other.op,
                        displaces_prior=bool(other.remove=="park" and m.cold and other.op!="wake"),
                        immediate=float(immediate),acquire=float(acq),keep=float(keep),terminal=float(terminal),
                        hot=float(np.mean(hot)),stored=float(np.mean(stored))))
    save_json(file,dict(rows=rows))
    return rid


def main():
    with worker_lock(OUT/".lock"):
        c.verify(load_json(ART/"complete.json")["files"])
        c.verify(load_json(DIAG/"complete.json")["files"])
        c.seal(OUT/"protocol.json",[ROOT/"structure_r8.py",ROOT/"STRUCTURE.md",DIAG/"complete.json",ART/"complete.json"])
        c.parallel(worker,EVAL_IDS)
        result={}
        for label,caps in (("tight",(1,2)),("1",(1,)),("2",(2,)),("4",(4,))):
            result[label]={}
            for action in ("grow","prune","withdraw"):
                by=[]
                flat=[]
                for rid in EVAL_IDS:
                    rows=[r for r in load_json(OUT/f"{rid}.json")["rows"] if r["cap"] in caps and r["intervention"]==action]
                    if rows:
                        by.append([np.mean([r[k] for r in rows]) for k in METRICS])
                        flat+=rows
                result[label][action]=dict(events=len(flat),lineages=len(by),
                    displaces_prior=sum(r["displaces_prior"] for r in flat), alternatives=dict(Counter(r["alternative"] for r in flat)),
                    metrics={k:ci([v[j] for v in by]) for j,k in enumerate(METRICS)})
        save_json(OUT/"summary.json",result)
        done=OUT/"complete.json"
        c.seal(done,[f for f in c.tree(OUT) if f!=done])


if __name__=="__main__":
    main()
