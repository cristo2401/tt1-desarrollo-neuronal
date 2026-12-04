"""Paired, multi-encounter action values. Only the teacher and the evaluator may see judges."""
import numpy as np

from development import GROW_COST, advance, commit, native_choice
from organism import accuracy


def grade_task(model,task,judge):
    x,y = judge[task]
    return accuracy(model.predict(task,x),y)


def average(model,tags,judge):
    return float(np.mean([grade_task(model,k,judge) for k in sorted(tags)]))


def fork(acquisition, model, plan, t, events, paid, judge, start=0):
    position = t-start
    e = events[position].stream
    current = model.clone()
    guard = commit(current,plan,e.task,t,e.memory)
    arrival = grade_task(current,e.task,judge)
    advance(current,e,guard,end=4)
    early = grade_task(current,e.task,judge)
    advance(current,e,guard,first=4)
    acquisition_score = grade_task(current,e.task,judge)
    old = set(model.routes)-{e.task}
    retained = average(current,old,judge) if old else acquisition_score
    anchors = old|{e.task}
    horizon = min(2,len(events)-position-1)
    for k in range(position+1,position+1+horizon):
        visit = events[k]
        f = visit.stream
        follow = native_choice(acquisition,current,start+k,f.task,f.memory,paid[k].presented(visit.pool_x))
        g = commit(current,follow,f.task,start+k,f.memory)
        advance(current,f,g)
    later = average(current,anchors,judge)
    learning = (early+acquisition_score)/2
    fee = GROW_COST*(plan.kind=="grow")
    short = .25*arrival + .20*learning + .55*retained - fee
    long = .25*arrival + .20*learning + .25*retained + .30*later - fee
    return np.array([arrival,early,acquisition_score,retained,later,short,long])


OUTCOMES = ("arrival","early","acquire","retained","later","short","long")
