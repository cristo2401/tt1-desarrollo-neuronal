"""Out-of-task diagnostic. The four requests use separate copies of the same three-branch organism."""
import numpy as np

from active_r10 import LabelOracle
from arena_r9 import make
from arena_r10 import draw_pool
from arena_r11 import ART, banks_for, rng
from neurodev_galaxy2.durability import load_json, save_json
from organism import Action, Organism, accuracy
from stats_r8 import ci
from stop_r11 import FIXED, StoppingController
from streams import EVAL_IDS, RULES
from teach_r10 import fit_branch

ROLES = ("trio_fit","trio_replay","trio_pool","trio_judge")
METHODS = (*FIXED,"confidence","selected")
MODES = ("uniform","skew","missing")


def trio(banks,rid,rep):
    g = rng("four requests",rid,rep)
    pool = np.concatenate((RULES["EVAL"],1-RULES["EVAL"]))
    base = pool[g.integers(len(pool))]
    left,right = g.choice(8,2,replace=False)
    rules = np.tile(base,(4,1))
    rules[1,left] ^= 1
    rules[2,right] ^= 1
    rules[3,[left,right]] ^= 1
    rules[:3] = rules[g.permutation(3)].copy()
    model = Organism(2,"dynamic")
    memory = []
    checks = []
    for j,family in enumerate(("G","S","M")):
        weight = fit_branch(banks["trio_fit"],family,rules[j],g)
        model.apply(Action("grow",j,0,"park") if j==2 else Action("grow",j),j,j)
        model.live[j] = weight.copy()
        x,y = make(banks["trio_replay"],(family,rules[j]),8,g)
        memory.append((x,y,np.full(8,j)))
        hx,hy = make(banks["trio_judge"],("M",rules[j]),256,g)
        checks.append(accuracy(model.predict(j,hx),hy))
    model.check()
    return model,tuple(np.concatenate(cols) for cols in zip(*memory,strict=True)),rules,(left,right),checks,g


def worker(rid):
    path = ART/"triads"/(rid+".json")
    if path.exists():
        load_json(path)
        return rid
    banks = banks_for(rid,ROLES)
    policy = StoppingController.load()
    rows = []
    for rep in range(32):
        model,memory,rules,(left,right),comp,g = trio(banks,rid,rep)
        for mode in MODES:
            x,cells = draw_pool(banks["trio_pool"],"M",g,mode,left)
            available = bool(left in cells and right in cells)
            arms = {}
            for method in METHODS:
                choices,costs,indices = [],[],[]
                for rule in rules:
                    oracle = LabelOracle(2*rule[cells]-1)
                    answer = policy.propose(model,3,3,memory,x,oracle.request,method)
                    assert oracle.ordered==answer.indices
                    choices.append(-1 if answer.action.op=="grow" else answer.action.source)
                    costs.append(len(oracle.ordered))
                    indices.append(answer.indices)
                if not available:
                    assert choices!=[0,1,2,-1]
                arms[method] = dict(choices=choices,costs=costs,indices=indices if rep==0 else [])
            rows.append(dict(rep=rep,mode=mode,pool_complete=available,competence=comp,arms=arms))
    save_json(path,dict(rows=rows))
    return rid


def summarize():
    records = [load_json(ART/"triads"/(rid+".json"))["rows"] for rid in EVAL_IDS]
    results = {}
    for mode in MODES:
        all_groups = [[r for r in group if r["mode"]==mode] for group in records]
        vectors,table = {},{}
        for method in METHODS:
            values = []
            for group in all_groups:
                actions = np.array([r["arms"][method]["choices"] for r in group])
                correct = actions==np.array([0,1,2,-1])
                costs = np.array([r["arms"][method]["costs"] for r in group])
                values.append([correct.all(1).mean(),correct[:,:3].mean(),correct[:,3].mean(),costs.mean(),
                               (16-costs.mean())/16,np.mean(costs[:,:3]),np.mean(costs[:,3])])
            vectors[method] = np.asarray(values)
            keys = ("joint","known","novel","labels","savings","known_labels","novel_labels")
            table[method] = {k:ci(vectors[method][:,i]) for i,k in enumerate(keys)}
        comparisons = {a+"-"+b:{k:ci((vectors[a]-vectors[b])[:,i]) for i,k in enumerate(keys)}
                       for a,b in (("selected","fixed16"),("selected","fixed8"),("selected","confidence"),("fixed8","fixed16"))}
        z = comparisons["selected-fixed16"]
        eligible = table["selected"]["savings"]["mean"]>=.20 and z["joint"]["ci"][0]>=-.03 and z["novel"]["ci"][0]>=-.03
        results[mode] = dict(table=table,contrasts=comparisons,diagnostic_pass=bool(eligible),
                             n=sum(map(len,all_groups)),adequate=sum(min(r["competence"])>=.90 for g in all_groups for r in g),
                             two_witnesses=sum(r["pool_complete"] for g in all_groups for r in g))
    return results
