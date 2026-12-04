"""Equivalent policies share computation only while their complete action histories coincide."""
from collections import defaultdict

import numpy as np

from active_r10 import LabelOracle
from development import acquire, advance, commit, menu
from organism import Organism
from persistence_r12 import score
from policy_r13 import ARMS


def trajectories(policy,events,cap,assignments,common=None):
    # A group carries a single exact history and a set of policies still on it.
    groups = [(Organism(cap,"dynamic"),[],list(assignments))]
    for t,v in enumerate(events):
        e = v.stream
        next_groups = []
        for model,history,keys in groups:
            if common is None:
                oracle = LabelOracle(v.pool_y)
                paid = acquire(policy.acquisition,model,t,e.task,e.memory,v.pool_x,oracle.request)
                assert paid.indices==oracle.ordered
            else:
                paid = common[t]
            assert len(set(paid.indices))==8 and paid.indices[:4]==[0,1,2,3]
            frame = menu(policy.acquisition,model,t,e.task,e.memory,paid.presented(v.pool_x))
            partitions = defaultdict(list)
            for key in keys:
                method,configuration = assignments[key]
                index = policy.choose(frame,method,configuration)
                partitions[index].append(key)
            for ix,members in partitions.items():
                child = model.clone()
                plan = frame.plans[ix]
                guard = commit(child,plan,e.task,t,e.memory)
                advance(child,e,guard,end=4)
                fourth = child.snapshot()
                advance(child,e,guard,first=4)
                child.check()
                stage = dict(task=e.task,plan=plan.pack(),novel=frame.novel,indices=paid.indices,labels=paid.labels,
                             fourth=fourth,post=child.snapshot())
                next_groups.append((child,[*history,stage],members))
        groups = next_groups
    return {key:trace for _,trace,keys in groups for key in keys}


def trace_indices(policy,env,cap,paid,parent_history):
    model = Organism(cap,"dynamic")
    result = []
    for t,v in enumerate(env):
        e = v.stream
        frame = menu(policy.acquisition,model,t,e.task,e.memory,paid[t].presented(v.pool_x))
        choices = {m:policy.choose(frame,m) for m in ARMS}
        result.append(dict(plans=[p.pack() for p in frame.plans],choices=choices))
        model = Organism.restore(parent_history[t]["post"])
    return result
