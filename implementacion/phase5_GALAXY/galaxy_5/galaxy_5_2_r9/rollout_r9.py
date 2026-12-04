from collections import Counter
from dataclasses import asdict,replace
import numpy as np

from arena_r9 import rng
from controller import frame,decision,remembered
from metric_r9 import LOSSES,similarities
from organism import Action,Organism,accuracy,fit_visit,grade
from policy_r8 import choose


def follow(stream,cap,kind,method,threshold,prior,models,encoders,*,placebo=None):
    m=Organism(cap,kind)
    stages=[]
    for t,e in enumerate(stream):
        shadow={}
        if method=="r8_four":
            a,_=choose(m,e,t,"trees",{"trees":prior},quota=4)
            prechecks=0
        else:
            f=frame(m,e,t,prior)
            idx=decision(f,method,threshold,models,encoders)
            a=f.actions[idx]
            prechecks=f.concrete
            if placebo is not None:
                px,py=e.support
                gen=rng("shuffle support",*placebo,t)
                sh=frame(m,replace(e,support=(px,py[gen.permutation(len(py))])),t,prior)
                shadow["labels"]=asdict(sh.actions[decision(sh,method,threshold,models,encoders)])
                if method in LOSSES:
                    shadow["metric"]=asdict(f.actions[decision(f,method,threshold,models,encoders,rotate=True)])
                    elig=np.flatnonzero(f.trained[:f.n])
                    if len(elig):
                        for k in (*LOSSES,"raw","direct"):
                            if k=="direct":
                                best=max(elig,key=lambda i:(f.historic[i,1],f.historic[i,0],f.original[i]))
                            else:
                                val=similarities(f.query[None],f.proto[None],k,encoders)[0]
                                best=elig[np.argmax(val[elig])]
                            shadow["standalone_"+k]=asdict(f.actions[best])
        assert a in m.actions()
        kind_at_choice="existing" if remembered(m,a) else "neutral"
        m.apply(a,e.task,t)
        fit_visit(m,e,steps=1)
        one=m.snapshot()
        fit_visit(m,e,first=1)
        m.check()
        stages.append(dict(task=e.task,action=asdict(a),source_kind=kind_at_choice,one=one,post=m.snapshot(),
                           previews=4,prechecks=prechecks,shadow=shadow))
    return dict(kind=kind,cap=cap,method=method,threshold=threshold,stages=stages)


def immediate(m,a,task,t,panel):
    v=m.clone()
    v.apply(a,task,t)
    x,y=panel
    return accuracy(v.predict(task,x),y)


def grade_record(record,outer,origins,advisor=None):
    before=Organism(record["cap"],record["kind"])
    seen,seen_rules=set(),set()
    rows=[]
    for t,s in enumerate(record["stages"]):
        task=s["task"]
        first=task not in seen
        alias=first and origins[task] in seen_rules
        a=Action(**s["action"])
        now=immediate(before,a,task,t,outer[task])
        one=Organism.restore(s["one"])
        post=Organism.restore(s["post"])
        seen.add(task)
        scores=grade(post,outer,sorted(seen))
        row=dict(task=task,first=first,alias=alias,pre=now,one=grade(one,outer,[task])[task],
                 learned=scores[task],old={str(k):v for k,v in scores.items()},op=a.op,
                 choice=s["source_kind"],prechecks=s["prechecks"],shadow={})
        if first and advisor is not None:
            options={}
            for candidate in before.actions():
                if remembered(before,candidate):
                    options.setdefault(candidate.source,candidate)
            if options:
                best=max(options.values(),key=lambda act:immediate(before,act,task,t,advisor[task]))
                row["best_existing"]=immediate(before,best,task,t,outer[task])
            else:
                row["best_existing"]=None
            for key,act in s["shadow"].items():
                row["shadow"][key]=immediate(before,Action(**act),task,t,outer[task])
        rows.append(row)
        seen_rules.add(origins[task])
        before=post
    final=rows[-1]
    prev=set(seen)-{final["task"]}
    transfer=[r for r in rows if r["alias"]]
    assert len(transfer)==2
    avg=lambda values:float(np.mean(values))
    metrics=dict(transfer=avg([r["pre"] for r in transfer]),acquire=avg([r["learned"] for r in rows if r["first"]]),
                 novel=avg([r["pre"] for r in rows if r["first"] and not r["alias"]]),
                 retention=avg([final["old"][str(k)] for k in prev]),
                 forgetting=avg([max(r["old"][str(k)] for r in rows if str(k) in r["old"])-final["old"][str(k)] for k in prev]),
                 one=avg([r["one"] for r in rows if r["first"]]),
                 stored=avg([len(s["post"]["live"])+len(s["post"]["cold"]) for s in record["stages"]]),
                 proposals=avg([r["prechecks"] for r in rows]))
    return dict(rows=rows,metrics=metrics)


def objective(metrics):
    return .50*metrics["transfer"]+.40*metrics["retention"]+.10*metrics["acquire"]
