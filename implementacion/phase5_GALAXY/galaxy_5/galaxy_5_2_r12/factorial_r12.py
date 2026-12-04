"""Cross storage capacity with similarity of the second branch, holding the problem and paid queries fixed."""
from dataclasses import asdict

import numpy as np
import torch

from active_r10 import LabelOracle, Support, observed_cells
from arena_r9 import make
from campaign_r8 import seal, tree
from development import Plan, menu
from experiment import verify
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from organism import Action, Organism
from policy_r12 import DevelopmentController
from report_r12 import estimate
from streams import RULES
from teach_r10 import fit_branch
from train_r12 import configure, parallel
from trajectory_r12 import decision_index
from twins_r12 import fork
from world_r12 import ART,EVAL_IDS,PUBLIC,ROOT,ancestry,raw,rng,stream

OUT = ROOT/"analysis"/"capacity_similarity"
CASES = 16
ROLES = (*PUBLIC,"fit","replay")
METHODS = ("long","r11","strict","no_protect")


@torch.inference_mode()
def sensors(roles,device):
    original = ancestry()
    for group in range(6):
        ids,readers = readers_group(group,*original,device)
        for rid,net in zip(ids,readers,strict=True):
            for role in roles:
                p = OUT/"sensors"/role/(rid+".json")
                if p.exists():
                    continue
                data = {}
                for family,(x,y) in raw(rid,"F_"+role).items():
                    z = net(family,x.to(device)).cpu()
                    assert torch.isfinite(z).all()
                    data[family] = torch.stack([z[y==k] for k in (0,1)])
                save_checkpoint(p,dict(reader=rid,role=role,**data))


def load_banks(rid,roles):
    bank = {}
    for role in roles:
        s = load_checkpoint(OUT/"sensors"/role/(rid+".json"),device=torch.device("cpu"))
        assert s["reader"]==rid and s["role"]==role
        bank["F_"+role] = {k:s[k].numpy() for k in ("G","S")}
    return bank


def case(rid,rep,similarity,banks):
    gen = rng("factorial",rid,rep)
    base = RULES["EVAL"][gen.integers(len(RULES["EVAL"]))].copy()
    base ^= gen.integers(2)
    left,right = gen.choice(8,2,replace=False)
    target = base.copy()
    target[[left,right]] ^= 1
    other = 1-base
    if similarity=="near":
        other = base.copy()
        other[left] ^= 1
    alternate = rep%2
    goals = (other,base) if alternate else (base,other)
    buffers, tasks, weights = {},{2:("M",target)},[]
    for tag,rule in enumerate(goals):
        family = ("G","S")[tag]
        tasks[tag] = (family,rule)
        weights.append(fit_branch(banks["F_fit"],family,rule,rng("factorial fit",rid,rep,tag)))
        x,y = make(banks["F_replay"],tasks[tag],8,rng("factorial replay",rid,rep,tag))
        buffers[tag] = list(zip(x,y,strict=True))
    future = gen.permutation(2).tolist()
    visits = stream(banks,"F",[2,*future],tasks,("factorial visits",rid,rep),initial=buffers)
    receipts = []
    for v in visits:
        cells = observed_cells(v.pool_x)
        ix = list(range(4))
        counts = np.bincount(cells[:4],minlength=8)
        used = np.arange(len(cells))<4
        for _ in range(4):
            j = int(np.argmin(np.where(used,np.inf,counts[cells])))
            ix.append(j)
            counts[cells[j]] += 1
            used[j] = True
        oracle = LabelOracle(v.pool_y)
        observed = np.r_[oracle.request(ix[:4]),oracle.request(ix[4:])].tolist()
        receipts.append(Support(oracle.ordered,observed))
    return tasks,weights,visits,receipts


def organism(weights,cap):
    m = Organism(cap,"dynamic")
    for tag,w in enumerate(weights):
        act = Action("grow",1,0,"park") if cap==1 and tag==1 else Action("grow",tag)
        m.apply(act,tag,tag)
        m.live[tag] = w.copy()
    m.check()
    assert all(np.array_equal(m.weights(k),w) for k,w in enumerate(weights))
    return m


def worker(job):
    rid,score = job
    directory = "scores" if score else "decisions"
    target = OUT/directory/(rid+".json")
    if target.exists():
        load_json(target)
        return
    bank = load_banks(rid,(*ROLES,"judge") if score else ROLES)
    ctl = DevelopmentController.load()
    sealed = load_json(OUT/"decisions"/(rid+".json"))["rows"] if score else None
    result = []
    for rep in range(CASES):
        common = None
        for similarity in ("base","near"):
            tasks,weights,visits,paid = case(rid,rep,similarity,bank)
            v = visits[0]
            invariant = ([s.indices for s in paid],paid[0].labels)
            if common is not None:
                assert invariant==common
            common = invariant
            if score:
                judge = {k:make(bank["F_judge"],spec,512,rng("factorial judge",rid,rep,k)) for k,spec in tasks.items()}
            for cap in (1,2):
                m = organism(weights,cap)
                f = menu(ctl.acquisition,m,2,2,v.stream.memory,paid[0].presented(v.pool_x))
                row = dict(rep=rep,similarity=similarity,cap=cap,indices=[s.indices for s in paid],
                           labels=paid[0].labels,novel=f.novel,plans=[p.pack() for p in f.plans],choices={k:decision_index(ctl,f,k) for k in METHODS})
                if score:
                    assert row==sealed[len(result)]
                    outcomes = np.array([fork(ctl.acquisition,m,p,2,visits,paid,judge,start=2) for p in f.plans])
                    grows = np.array([p.kind=="grow" for p in f.plans])
                    y = outcomes[:,-1]
                    x,labels = judge[2]
                    best_accuracy = max(np.mean((x[:,1]+x@w>0)==(labels>0)) for w in weights)
                    row.update(growth_advantage=float(max(y[grows])-max(y[~grows])),stored=float(best_accuracy),outcomes=outcomes.tolist())
                result.append(row)
    save_json(target,dict(reader=rid,rows=result))


def summary():
    records = [load_json(OUT/"scores"/(r+".json"))["rows"] for r in EVAL_IDS]
    vectors,table = {},{}
    for similarity in ("base","near"):
        for cap in (1,2):
            key = f"{similarity}_{cap}"
            payload = []
            for rows in records:
                rs = [r for r in rows if r["similarity"]==similarity and r["cap"]==cap]
                assert len(rs)==CASES
                kinds = [Plan.unpack(r["plans"][r["choices"]["long"]]).kind for r in rs]
                strict = [Plan.unpack(r["plans"][r["choices"]["strict"]]).kind for r in rs]
                loss = [max(y[-1] for y in r["outcomes"])-r["outcomes"][r["choices"]["long"]][-1] for r in rs]
                payload.append(dict(grow=np.mean([k=="grow" for k in kinds]),adapt=np.mean([k=="adapt" for k in kinds]),
                                    strict_grow=np.mean([k=="grow" for k in strict]),growth_advantage=np.mean([r["growth_advantage"] for r in rs]),
                                    best_existing=np.mean([r["stored"] for r in rs]),regret=np.mean(loss)))
            vectors[key]={k:np.array([r[k] for r in payload]) for k in payload[0]}
            table[key]={k:estimate(v) for k,v in vectors[key].items()}
    contrasts = {f"{a}-{b}":{k:estimate(v-vectors[b][k]) for k,v in vectors[a].items()} for a,b in (
        ("base_2","base_1"),("near_2","near_1"),("near_1","base_1"),("near_2","base_2"))}
    interaction = {k:estimate(v-vectors["near_1"][k]-vectors["base_2"][k]+vectors["base_1"][k]) for k,v in vectors["near_2"].items()}
    save_json(OUT/"summary.json",dict(table=table,contrasts=contrasts,interaction=interaction,states=len(EVAL_IDS)*CASES*4,states_per_cell=len(EVAL_IDS)*CASES))


def main():
    device=configure()
    with worker_lock(OUT/".lock"):
        protocol = OUT/"protocol.json"
        seal(protocol,[ROOT/"FACTORIAL.md",ROOT/"factorial_r12.py",ART/"complete.json",ROOT/"analysis"/"verification_seal.json"])
        complete = OUT/"complete.json"
        if complete.exists():
            verify(load_json(complete)["files"])
            return
        chosen = OUT/"decision_seal.json"
        if not chosen.exists():
            sensors(ROLES,device)
            parallel(worker,[(r,False) for r in EVAL_IDS])
            seal(chosen,[protocol,*tree(OUT/"decisions"),*(p for role in ROLES for p in tree(OUT/"sensors"/role))])
        verify(load_json(chosen)["files"])
        sensors(("judge",),device)
        parallel(worker,[(r,True) for r in EVAL_IDS])
        summary()
        seal(complete,tree(OUT))
        verify(load_json(complete)["files"])
        print("Factorial de capacidad y cercanía completado.",flush=True)


if __name__=="__main__":
    main()
