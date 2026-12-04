"""Rollout commitments use only public support; judges are passed separately after the rollout."""
import numpy as np

from active_r10 import LabelOracle, coefficient_bank
from development import GROW_COST, Plan, advance, commit, menu
from organism import Organism, accuracy, grade
from policy_r12 import ARMS
from twins_r12 import grade_task

EVAL_ARMS = (*ARMS,"short_matched")


def decision_index(policy,frame,method):
    if method=="short_matched":
        return policy.choose(frame,"short",policy.config["long"])
    return policy.choose(frame,method)


def trajectory(policy,events,cap,method,common=None,config=None):
    model = Organism(cap,"dynamic")
    result = []
    for t,v in enumerate(events):
        e = v.stream
        if common is None:
            oracle = LabelOracle(v.pool_y)
            decision = policy.propose(model,t,e.task,e.memory,v.pool_x,oracle.request,method)
            paid, plan, novel = decision.support,decision.plan,decision.rejects_branches
            assert paid.indices == oracle.ordered
        else:
            paid = common[t]
            frame = menu(policy.acquisition,model,t,e.task,e.memory,paid.presented(v.pool_x))
            ix = decision_index(policy,frame,method) if config is None else policy.choose(frame,method,config)
            plan,novel = frame.plans[ix],frame.novel
        if len(set(paid.indices))!=8 or plan.action not in model.actions():
            raise ValueError("illegal commitment")
        guard = commit(model,plan,e.task,t,e.memory)
        advance(model,e,guard,end=4)
        fourth = model.snapshot()
        advance(model,e,guard,first=4)
        model.check()
        result.append(dict(task=e.task,plan=plan.pack(),novel=novel,indices=paid.indices,labels=paid.labels,
                           fourth=fourth,post=model.snapshot()))
    return result


def score(stages,cap,identities,judge,advisor=None):
    seen,functions = set(),set()
    model = Organism(cap,"dynamic")
    rows = []
    for t,s in enumerate(stages):
        tag,plan = s["task"],Plan.unpack(s["plan"])
        x,y = judge[tag]
        available = None
        if advisor is not None and model.touched:
            ax,ay = advisor[tag]
            winner = max(coefficient_bank(model),key=lambda w:accuracy(ax[:,1]+ax@w,ay))
            available = accuracy(x[:,1]+x@winner,y)
        first = tag not in seen
        alias = first and identities[tag] in functions
        seen.add(tag)
        functions.add(identities[tag])
        model.apply(plan.action,tag,t)
        arrival = grade_task(model,tag,judge)
        early = grade_task(Organism.restore(s["fourth"]),tag,judge)
        model = Organism.restore(s["post"])
        learned = grade_task(model,tag,judge)
        rows.append(dict(task=tag,first=first,alias=alias,action=plan.kind,novel=bool(s["novel"]),arrival=arrival,
                    early=early,learned=learned,available=available,
                    avoid=bool(available is not None and available>=.90 and plan.kind=="grow")))
    old = seen-{tag}
    assert len(rows)==12 and sum(v["alias"] for v in rows)==2 and len(old)==5
    final = grade(model,judge,sorted(old))
    transfer = np.mean([r["arrival"] for r in rows if r["alias"]])
    retention = np.mean(list(final.values()))
    early,acquire = [np.mean([r[key] for r in rows if r["first"]]) for key in ("early","learned")]
    metrics = dict(transfer=transfer,retention=retention,early=early,acquire=acquire)
    metrics.update({k:np.mean([r["action"]==k for r in rows]) for k in ("reuse","adapt","grow")})
    metrics["avoidable"] = np.mean([r["avoid"] for r in rows])
    metrics["quality"] = .30*transfer+.35*retention+.20*early+.15*acquire
    metrics["J"] = metrics["quality"]-GROW_COST*metrics["grow"]
    return dict(metrics=metrics,rows=rows,final=final)
