from dataclasses import asdict
import numpy as np

from organism import Action, Organism, fit_visit, grade
from policy_r8 import choose
from streams import REPLAY, BLOCK, compose, rng, task_plan

CHECKS=(0,1,2,4,8,16)


def recovery_twins(m,stream,rid,order,specs,bank):
    task=stream[-1].task
    shared=m.kind=="shared"
    damaged=m.clone()
    if not shared:
        damaged.live[m.routes[task]]=np.zeros(8)
    twins={"damaged":damaged,"sham":m.clone()}
    gen=rng(rid,order,"repair_replay")
    x,y=compose(bank,specs[task],16*BLOCK,rng(rid,order,"repair_current"))
    mx,my,mt=stream[-1].memory
    result={str(0):{k:v.snapshot() for k,v in twins.items()}}
    for i in range(1,17):
        ids=gen.integers(len(my),size=REPLAY)
        section=slice((i-1)*BLOCK,i*BLOCK)
        for v in twins.values():
            v.update(task,x[section],y[section],mx[ids],my[ids],mt[ids])
        if i in CHECKS:
            result[str(i)]={k:v.snapshot() for k,v in twins.items()}
    return result


def follow(stream,cap,kind,policy,models,*,quota=None):
    m=Organism(cap,kind)
    stages=[]
    for t,e in enumerate(stream):
        before=m.snapshot()
        a,n=choose(m,e,t,policy,models,quota=quota)
        assert a in m.actions()
        old_cold=set(m.cold)
        m.apply(a,e.task,t)
        ready=m.snapshot()
        # Matched counterfactual for the gain of retrieving the actual archived weights.
        wipe=None
        if a.op=="wake":
            wipe=m.clone()
            wipe.live[a.source]=np.zeros(8)
        fit_visit(m,e,steps=1)
        one=m.snapshot()
        fit_visit(m,e,first=1)
        wiped=None
        if wipe is not None:
            fit_visit(wipe,e)
            wiped=wipe.snapshot()
        m.check()
        stages.append(dict(before=before,action=asdict(a),task=e.task,ready=ready,one=one,post=m.snapshot(),
                wipe_post=wiped,candidates=n,overwritten=len(old_cold-set(m.cold)-set(m.live))))
    return m,stages


def score_trajectory(record,panels,check,repair,specs,origins):
    stages=record["stages"]
    seen,known_rules=set(),set()
    rows=[]
    for stage in stages:
        task=stage["task"]
        pre,ready,one,post=[Organism.restore(stage[k]) for k in ("before","ready","one","post")]
        seen.add(task)
        after=grade(post,panels,sorted(seen))
        old=grade(pre,panels,[task])[task]
        early=grade(ready,panels,[task])[task]
        blank=ready.clone()
        slot=blank.routes.get(task)
        if slot is not None:
            blank.live[slot]=np.zeros(8)
        scratch=grade(blank,panels,[task])[task]
        a=stage["action"]
        allhot=grade(post,panels,sorted(seen),cold=False)
        row=dict(task=task,family=specs[task][0],first=task not in pre.routes,known_rule=origins[task] in known_rules,
                 before_support=old,preupdate=early,scratch=scratch,one=grade(one,panels,[task])[task],
                 scores=after,live_only=allhot,live=len(post.live),stored=len(post.live)+len(post.cold),
                 cold_reads=sum(post.routes.get(oldtask) in post.cold for oldtask in seen),
                 requests=len(seen),action=a,checks=stage["candidates"],lost_cold=stage["overwritten"],
                 withdrawn=int(len(post.live)<len(pre.live)),stored_drop=int(len(post.touched)<len(pre.touched)),
                 volunteered=int(a["op"]=="reuse" and a["victim"]>=0))
        if stage["wipe_post"] is not None:
            wipe=Organism.restore(stage["wipe_post"])
            row["wake_gain"]=[early-scratch,after[task]-grade(wipe,panels,[task])[task]]
        known_rules.add(origins[task])
        rows.append(row)

    final=rows[-1]
    last=final["task"]
    previous=sorted(seen-{last})
    def mean(xs):
        return float(np.mean(xs))
    outcome=dict(retention=mean([final["scores"][k] for k in previous]),
            online=mean([final["live_only"][k] for k in previous]),
            end_all=mean(list(final["scores"].values())),
            forgetting=mean([max(r["scores"][k] for r in rows if k in r["scores"])-final["scores"][k] for k in previous]),
            acquire=mean([r["scores"][r["task"]] for r in rows if r["first"]]),
            few=mean([r["one"] for r in rows if r["first"]]),
            transfer=mean([r["preupdate"] for r in rows if r["first"] and r["known_rule"]]),
            transfer_blank=mean([r["scratch"] for r in rows if r["first"] and r["known_rule"]]),
            before_support=mean([r["before_support"] for r in rows if r["first"] and r["known_rule"]]),
            novel=mean([r["preupdate"] for r in rows if r["first"] and not r["known_rule"]]),
            avg_hot=mean([r["live"] for r in rows]), avg_stored=mean([r["stored"] for r in rows]),
            decisions=sum(r["checks"] for r in rows))
    recovery={}
    for arm in ("sham","damaged"):
        vals={}
        for n in CHECKS:
            replica=Organism.restore(record["recovery"][str(n)][arm])
            vals[str(n)]=grade(replica,repair,[last])[last]
        recovery[arm]=vals
    reference=Organism.restore(stages[-1]["post"])
    lesioned=Organism.restore(record["recovery"]["0"]["damaged"])
    pre=grade(reference,check,[last])[last]
    after=grade(lesioned,check,[last])[last]
    threshold=recovery["sham"]["0"]-.02
    recovery.update(eligible=bool(pre>=.70 and pre-after>=.10),criterion_before=pre,criterion_after=after,
                    target=threshold,hit=next((n for n in CHECKS if recovery["damaged"][str(n)]>=threshold),None),
                    sham_hit=next((n for n in CHECKS if recovery["sham"][str(n)]>=threshold),None))
    return dict(stages=rows,metrics=outcome,recovery=recovery)
