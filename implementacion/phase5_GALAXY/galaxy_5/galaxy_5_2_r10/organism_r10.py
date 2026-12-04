"""Public two-stage development decision and closed-loop, paired trajectories."""
from dataclasses import asdict

import numpy as np

from active_r10 import Committee, LabelOracle, acquire, coefficient_bank, observed_cells
from adn_r9 import DevelopmentController
from arena_r10 import ART, R9
from metric_r9 import load_encoders
from neurodev_galaxy2.durability import load_json
from organism import Action, Organism, accuracy, fit_visit, grade
from teach_r10 import load_nets


class ActiveDevelopmentController:
    def __init__(self, final, encoders, nets, exploration):
        self.final = final
        self.encoders = encoders
        self.nets = nets
        self.exploration = exploration

    @classmethod
    def load(cls, *, calibrated=True):
        if calibrated:
            from experiment import verify
            verify(load_json(ART/"selection_seal.json")["files"])
            files = load_json(ART/"fit_seal.json")["files"]
            verify({k:v for k,v in files.items() if k.startswith(str(ART/"models")+"/")})
            source = load_json(R9/"artifacts/fit_seal.json")["files"]
            verify({k:v for k,v in source.items() if k.startswith(str(R9/"artifacts/meta")+"/proto_")})
        alpha = load_json(ART/"selection.json")["exploration"] if calibrated else .5
        return cls(DevelopmentController.load("direct"),load_encoders()["proto"],load_nets(),alpha)

    def propose(self, organism, visit, task, memory, pool, request, method, exploration=None):
        committee = Committee(pool,coefficient_bank(organism),self.encoders)
        support = acquire(committee,request,method,self.nets,self.exploration if exploration is None else exploration)
        action = self.final.propose(organism,visit,task,support.presented(committee.x),memory)
        return action, support


def trial(policy, organism, t, visit, method, alpha):
    oracle = LabelOracle(visit.pool_y)
    event = visit.stream
    action,support = policy.propose(organism,t,event.task,event.memory,visit.pool_x,oracle.request,method,alpha)
    if oracle.ordered!=support.indices or len(oracle.ordered)!=16 or action not in organism.actions():
        raise RuntimeError("invalid commitment")
    return action, support


def trajectory(policy, visits, capacity, method, alpha, alternatives=()):
    model = Organism(capacity,"dynamic")
    stages = []
    for t, v in enumerate(visits):
        e = v.stream
        action,support = trial(policy,model,t,v,method,alpha)
        shadows = {}
        if alternatives and e.task not in model.routes:
            for other in alternatives:
                alternate,other_support = trial(policy,model,t,v,other,alpha)
                shadows[other] = dict(action=asdict(alternate),indices=other_support.indices)
        trained = len(coefficient_bank(model))
        model.apply(action,e.task,t)
        fit_visit(model,e)
        model.check()
        stages.append(dict(task=e.task,action=asdict(action),indices=support.indices,labels=support.labels,
                           cells=len(np.unique(observed_cells(v.pool_x[support.indices]))),
                           trained=trained,post=model.snapshot(),shadows=shadows))
    return dict(capacity=capacity,method=method,stages=stages)


def score(track, panels, origins, advisor=None):
    before = Organism(track["capacity"],"dynamic")
    seen, rules, rows = set(), set(), []
    for t,s in enumerate(track["stages"]):
        task, a = s["task"], Action(**s["action"])
        first = task not in seen
        alias = first and origins[task] in rules
        x,y = panels[task]
        def arrival(action):
            v = before.clone()
            v.apply(action,task,t)
            return accuracy(v.predict(task,x),y)
        pre = arrival(a)
        shadow = {k:arrival(Action(**item["action"])) for k,item in s["shadows"].items()}
        opportunity = None
        if alias and advisor is not None:
            coefficients = coefficient_bank(before)
            if coefficients:
                ax,ay = advisor[task]
                w = max(coefficients,key=lambda c:accuracy(ax[:,1]+ax@c,ay))
                opportunity = accuracy(x[:,1]+x@w,y)
        seen.add(task)
        rules.add(origins[task])
        after = Organism.restore(s["post"])
        scores = grade(after,panels,sorted(seen))
        rows.append(dict(task=task,first=first,alias=alias,pre=pre,learned=scores[task],
                         old={str(k):v for k,v in scores.items()},shadow=shadow,opportunity=opportunity,
                         built=a.op=="grow",cells=s["cells"]))
        before = after
    last = rows[-1]
    old = set(seen)-{last["task"]}
    transfers = [r for r in rows if r["alias"]]
    assert len(transfers)==2 and len(old)==5
    metrics = dict(transfer=np.mean([r["pre"] for r in transfers]),
                   retention=np.mean([last["old"][str(k)] for k in old]),
                   acquire=np.mean([r["learned"] for r in rows if r["first"]]),
                   coverage=np.mean([r["cells"] for r in rows]),
                   growth=np.mean([r["built"] for r in rows]))
    return dict(metrics=metrics, rows=rows)
