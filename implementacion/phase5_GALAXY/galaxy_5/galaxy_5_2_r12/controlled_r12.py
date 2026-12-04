"""Known, nearby and distant requests with free capacity or three occupied slots."""
from dataclasses import asdict
import numpy as np

from active_r10 import Support
from arena_r9 import make
from development import Plan, common_support, menu
from organism import Action, Organism, accuracy
from trajectory_r12 import EVAL_ARMS, decision_index
from streams import RULES
from teach_r10 import fit_branch
from twins_r12 import OUTCOMES, fork
from world_r12 import rng, stream

FIXTURES = 20
PUBLIC_ROLES = ("C_fit","C_replay","C_pool","C_current","C_extra")


def prepare(rid,rep,count,banks):
    if count not in (1,3):
        raise ValueError("one or three installed branches")
    gen = rng("fixture",rid,rep)
    b = RULES["EVAL"][gen.integers(len(RULES["EVAL"]))].copy()
    b ^= gen.integers(2)
    left,right = gen.choice(8,2,replace=False)
    rules = np.tile(b,(5,1))
    rules[1,left] ^= 1
    rules[2,right] ^= 1
    rules[3,[left,right]] ^= 1
    rules[4] = 1-b
    model = Organism(2,"dynamic")
    buffers = {}
    tasks = {}
    for tag,family in enumerate(("G","S","M")[:count]):
        task = (family,rules[tag])
        tasks[tag] = task
        w = fit_branch(banks["C_fit"],family,rules[tag],rng("fit trio",rid,rep,tag))
        model.apply(Action("grow",tag,0,"park") if tag==2 else Action("grow",tag),tag,tag)
        model.live[tag] = w.copy()
        x,y = make(banks["C_replay"],task,8,rng("old memories",rid,rep,tag))
        buffers[tag] = list(zip(x,y,strict=True))
    model.check()
    return model,buffers,tasks,rules


def request(rid,rep,count,j,banks,buffers,known,rules):
    key = ("controlled experience",rid,rep,count)
    gen = rng(*key,"later")
    tags = gen.permutation(count).tolist()
    # For each possible instruction the public pool, later tasks and ordering are matched.
    tasks = dict(known)
    tasks[3] = ("M",rules[j])
    sequence = [3,tags[0],tags[1%count]]
    return stream(banks,"C",sequence,tasks,key,initial=buffers),tasks


def options(rid,banks,policy):
    records = []
    for rep in range(FIXTURES):
        for count in (1,3):
            model,memory,known,rules = prepare(rid,rep,count,banks)
            for j in (*range(count),3,4):
                visits,_ = request(rid,rep,count,j,banks,memory,known,rules)
                paid = common_support(policy.acquisition,visits,2,model,count)
                v = visits[0]
                frame = menu(policy.acquisition,model,count,3,v.stream.memory,paid[0].presented(v.pool_x))
                choices = {arm:decision_index(policy,frame,arm) for arm in EVAL_ARMS}
                records.append(dict(rep=rep,count=count,j=j,novel=frame.novel,
                    plans=[p.pack() for p in frame.plans],choices=choices,receipts=[asdict(s) for s in paid]))
    return records


def score(rid,banks,policy,records):
    scored = []
    previous = None
    for row in records:
        rep,count,j = (row[k] for k in ("rep","count","j"))
        if previous!=(rep,count):
            model,memory,known,rules = prepare(rid,rep,count,banks)
            previous = (rep,count)
        visits,tasks = request(rid,rep,count,j,banks,memory,known,rules)
        judge = {tag:make(banks["C_judge"],spec,512,rng("controlled judge",rid,rep,count,tag)) for tag,spec in tasks.items()}
        plans = [Plan.unpack(p) for p in row["plans"]]
        paid = [Support(**s) for s in row["receipts"]]
        for s,v in zip(paid,visits,strict=True):
            assert len(set(s.indices))==8 and np.array_equal(s.labels,v.pool_y[s.indices])
        outcomes = np.stack([fork(policy.acquisition,model,p,count,visits,paid,judge,start=count) for p in plans])
        x,y = judge[3]
        competence = [accuracy(model.predict(tag,x),y) for tag in known]
        scored.append(dict(rep=rep,count=count,j=j,novel=row["novel"],stored_accuracy=competence,
                           plans=row["plans"],choices=row["choices"],outcomes=outcomes.tolist()))
    return scored
