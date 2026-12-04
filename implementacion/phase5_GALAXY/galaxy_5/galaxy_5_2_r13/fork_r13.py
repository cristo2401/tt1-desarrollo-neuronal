"""Score a real structural intervention up to the last encounter, including its shared prefix."""
import numpy as np

from active_r10 import LabelOracle
from arena_r13 import J_WEIGHTS, alternative, flags
from development import GROW_COST, acquire, advance, commit, common_support, native_choice
from organism import Organism
from twins_r12 import average, grade_task

OUTCOMES = ("U2","J","transfer","retention","early","acquire","growth")
CLASSES = ("reuse","adapt","grow")


def reference_path(acq,events,cap):
    model = Organism(cap,"dynamic")
    paid,checkpoints = [],[]
    for t,v in enumerate(events):
        e = v.stream
        oracle = LabelOracle(v.pool_y)
        s = acquire(acq,model,t,e.task,e.memory,v.pool_x,oracle.request)
        assert len(s.indices)==8 and s.indices==oracle.ordered
        p = native_choice(acq,model,t,e.task,e.memory,s.presented(v.pool_x))
        g = commit(model,p,e.task,t,e.memory)
        advance(model,e,g)
        paid.append(s)
        checkpoints.append(model.snapshot())
    return paid,checkpoints


def other_future(acq,schedule,t,banks,paid,reference_states,cap):
    events = alternative(schedule,t,banks)
    initial = Organism.restore(reference_states[t])
    future_paid = common_support(acq,events[t+1:],cap,initial,t+1)
    return events,paid[:t+1]+future_paid


def contribution(gate,plan,arrival,early,learned):
    first,alias = gate
    return np.array([arrival*alias/2,0.,early*first/6,learned*first/6,(plan.kind=="grow")/12])


def prefix_step(model,plan,t,e,gate,judges):
    """Update the behavior phenotype once and score its common past separately with each judge."""
    g = commit(model,plan,e.task,t,e.memory)
    a = [grade_task(model,e.task,j) for j in judges]
    advance(model,e,g,end=4)
    early = [grade_task(model,e.task,j) for j in judges]
    advance(model,e,g,first=4)
    learned = [grade_task(model,e.task,j) for j in judges]
    return np.stack([contribution(gate,plan,i,v,f) for i,v,f in zip(a,early,learned,strict=True)])


def fork(acq,parent,action,t,events,paid,judge,gates,prefix,*,continuation=None):
    m = parent.clone()
    e = events[t].stream
    guard = commit(m,action,e.task,t,e.memory)
    arrival = grade_task(m,e.task,judge)
    advance(m,e,guard,end=4)
    early = grade_task(m,e.task,judge)
    advance(m,e,guard,first=4)
    learned = grade_task(m,e.task,judge)
    previous = set(parent.routes)-{e.task}
    now = average(m,previous,judge) if previous else learned
    anchors = previous|{e.task}
    components = prefix+contribution(gates[t],action,arrival,early,learned)
    until = min(t+2,len(events)-1)
    later = average(m,anchors,judge) if until==t else None
    for k in range(t+1,len(events)):
        v = events[k]
        event = v.stream
        public = paid[k].presented(v.pool_x)
        if continuation is None:
            next_plan = native_choice(acq,m,k,event.task,event.memory,public)
        else:
            next_plan = continuation(m,k,event,public)
        g = commit(m,next_plan,event.task,k,event.memory)
        first,alias = gates[k]
        a = grade_task(m,event.task,judge) if alias else 0.
        if first:
            advance(m,event,g,end=4)
            midway = grade_task(m,event.task,judge)
            advance(m,event,g,first=4)
            final = grade_task(m,event.task,judge)
        else:
            advance(m,event,g)
            midway=final=0.
        components += contribution(gates[k],next_plan,a,midway,final)
        if k==until:
            later = average(m,anchors,judge)
    old = set(m.routes)-{events[-1].stream.task}
    assert len(old)==5 and later is not None
    components[1] = average(m,old,judge)
    u = .25*arrival+.10*(early+learned)+.25*now+.30*later-GROW_COST*(action.kind=="grow")
    return np.r_[u,components@J_WEIGHTS,components]


def judge_actions(acq,m,frame,t,paths,judges,prefixes,ids):
    ans = []
    for (events,paid),judge,prefix in zip(paths,judges,prefixes,strict=True):
        gates = flags([v.stream.task for v in events],ids)
        ans.append(np.stack([fork(acq,m,p,t,events,paid,judge,gates,prefix) for p in frame.plans]))
    return np.stack(ans,axis=1)
