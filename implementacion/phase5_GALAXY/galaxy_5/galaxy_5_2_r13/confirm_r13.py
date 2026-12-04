"""Confirm the same-source protection head on fresh sensors, queries, streams and two-future judges."""
from collections import Counter
from functools import lru_cache

import numpy as np
import torch

from analysis_r13 import name, ratio
from arena_r13 import (ART, CAPS, EVAL_IDS, J_WEIGHTS, MAIN_PANELS, PUBLIC, ROOT, ancestry, flags, judge,
                       raw, schedule, sensor_roles, series)
from campaign_r8 import seal, tree
from development import Plan, menu, receipt
from experiment import verify
from fork_r13 import judge_actions, other_future, prefix_step, reference_path
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from organism import Organism
from policy_r13 import PRIMARY, TerminalController
from report_r12 import estimate
from rollout_r13 import score, trajectories
from run_r10 import fingerprint
from train_r12 import configure, parallel
from verify_r12 import audit_trajectory

OUT = ROOT/"analysis"/"confirmacion"
DIRECT, PAIRED, NATURAL = PRIMARY, "other_form", "paired_natural"
METHODS = ("r11","r12",DIRECT,PAIRED,NATURAL)
AUTO = METHODS[:-1]
BASE_REP = 200000


class StudyController:
    def __init__(self):
        self.native = TerminalController.load()
        self.acquisition = self.native.acquisition
        if self.native.choice != dict(kind="trees",form="direct",ratio=.20):
            raise ValueError("the predeclared trained configuration changed")
        self.paired = {**self.native.choice,"form":"paired"}

    def choose(self,frame,method,config=None):
        if method==NATURAL:
            return self.native.choose(frame,"j_natural",self.paired)
        return self.native.choose(frame,method)

    def propose(self,model,visit,task,memory,pool,request,method=DIRECT):
        if method not in AUTO:
            raise ValueError("method outside the autonomous comparison")
        return self.native.propose(model,visit,task,memory,pool,request,method)


@lru_cache(maxsize=1)
def deploy():
    return StudyController()


@torch.inference_mode()
def encode(roles,device):
    source = ancestry()
    for g in range(6):
        ids,readers = readers_group(g,*source,device)
        for rid,reader in zip(ids,readers,strict=True):
            for role in roles:
                path = OUT/"sensors"/role/(rid+".json")
                if path.exists():
                    continue
                values = {}
                for family,(x,y) in raw(rid,"confirmacion_"+role).items():
                    z = reader(family,x.to(device)).cpu()
                    assert torch.isfinite(z).all()
                    values[family] = torch.stack([z[y==b] for b in (0,1)])
                save_checkpoint(path,dict(reader=rid,role=role,**values))


@lru_cache(maxsize=2)
def banks(rid,roles):
    bank = {}
    for role in roles:
        obj = load_checkpoint(OUT/"sensors"/role/(rid+".json"),device=torch.device("cpu"))
        assert (rid,role)==(obj["reader"],obj["role"])
        bank[role] = {family:obj[family].numpy() for family in ("G","S")}
    return bank


def decide(job):
    rid,panel,rep = job
    bank = banks(rid,tuple(sensor_roles(series(panel),PUBLIC)))
    ctl = deploy()
    for order in (0,1):
        sched = schedule(rid,order,"EVAL",panel,BASE_REP+rep,bank)
        for cap in CAPS:
            path = OUT/"decisions"/name(rid,panel,rep,order,cap)
            if path.exists():
                load_json(path)
                continue
            paid,_ = reference_path(ctl.acquisition,sched.events,cap)
            matched = trajectories(ctl,sched.events,cap,{m:(m,None) for m in METHODS},paid)
            own, probes, parent = {},[],None
            if rep<2:
                own = trajectories(ctl,sched.events,cap,{m:(m,None) for m in AUTO})
                assert matched["r11"]==own["r11"]
                parent = "r11" if (rep+order+cap)%2==0 else "r12"
                model = Organism(cap,"dynamic")
                for t,v in enumerate(sched.events):
                    e = v.stream
                    fr = menu(ctl.acquisition,model,t,e.task,e.memory,paid[t].presented(v.pool_x))
                    choices = {m:ctl.choose(fr,m) for m in METHODS}
                    assert fr.plans[choices[parent]].pack()==matched[parent][t]["plan"]
                    probes.append(dict(plans=[p.pack() for p in fr.plans],choices=choices))
                    model = Organism.restore(matched[parent][t]["post"])
            save_json(path,dict(reader=rid,panel=panel,rep=rep,order=order,capacity=cap,stream=fingerprint(sched.events),
                      public=[dict(indices=p.indices,labels=p.labels) for p in paid],matched=matched,autonomous=own,parent=parent,probes=probes))


def interventions(ctl,sched,cap,bank,rec,judges):
    paid,refs = reference_path(ctl.acquisition,sched.events,cap)
    assert paid==[receipt(r) for r in rec["public"]]
    model,prefix = Organism(cap,"dynamic"),np.zeros((2,5))
    gates = flags(sched.sequence,sched.identities)
    result = []
    for t,v in enumerate(sched.events):
        e = v.stream
        fr = menu(ctl.acquisition,model,t,e.task,e.memory,paid[t].presented(v.pool_x))
        probe = rec["probes"][t]
        assert probe["plans"]==[p.pack() for p in fr.plans]
        assert probe["choices"]=={m:ctl.choose(fr,m) for m in METHODS}
        other = other_future(ctl.acquisition,sched,t,bank,paid,refs,cap)
        values = judge_actions(ctl.acquisition,model,fr,t,[(sched.events,paid),other],judges,prefix,sched.identities)
        np.testing.assert_allclose(values[:,:,1],values[:,:,2:]@J_WEIGHTS,rtol=0,atol=3e-15)
        result.append(dict(**probe,j=values[:,:,1].tolist()))
        p = fr.plans[probe["choices"][rec["parent"]]]
        prefix+=prefix_step(model,p,t,e,gates[t],judges)
        assert model.snapshot()==rec["matched"][rec["parent"]][t]["post"]
    return result


def assess(job):
    rid,panel,rep = job
    bank = banks(rid,tuple(sensor_roles(series(panel),(*PUBLIC,"judge","advisor","witness"))))
    ctl = deploy()
    for order in (0,1):
        sched = schedule(rid,order,"EVAL",panel,BASE_REP+rep,bank)
        external,advisor,witness = [judge(rid,order,"EVAL",panel,BASE_REP+rep,bank,key,n) for
                                   key,n in (("judge",512),("advisor",256),("witness",512))]
        for cap in CAPS:
            file = name(rid,panel,rep,order,cap)
            dest = OUT/"scores"/file
            if dest.exists():
                load_json(dest)
                continue
            record = load_json(OUT/"decisions"/file)
            assert fingerprint(sched.events)==record["stream"] and record["capacity"]==cap
            paid = [receipt(r) for r in record["public"]]
            checked = Counter()
            result = {}
            for src in ("matched","autonomous"):
                result[src] = {}
                for m,track in record[src].items():
                    z = score(track,cap,sched.identities,external,advisor)
                    audit_trajectory(ctl,m,src,track,z,cap,sched.events,sched.identities,paid,external,advisor,
                                     rep==0 and order==0 and cap==2,checked)
                    result[src][m] = z["metrics"]
            checks = interventions(ctl,sched,cap,bank,record,[external,witness]) if record["probes"] else []
            save_json(dest,dict(**result,forks=checks,audit=dict(checked)))


def diagnostics(groups):
    lineages = []
    for group in groups:
        counts = Counter()
        for scored in group:
            for f in scored["forks"]:
                j = np.asarray(f["j"])
                mask = np.array([Plan.unpack(p).protect for p in f["plans"]])
                counts.update(states=1,action_futures=j.size)
                if not mask.any():
                    continue
                gap = np.max(j[mask],axis=0)-np.max(j[~mask],axis=0)
                positive,negative = bool(np.all(gap>=.01)),bool(np.all(gap<=-.01))
                counts.update(eligible=1,positive=int(positive),negative=int(negative))
                for m,i in f["choices"].items():
                    if mask[i]:
                        counts[m+"_protect"]+=1
                        counts[m+"_true"]+=positive
                        counts[m+"_false"]+=negative
                        counts[m+"_near"]+=int(positive and np.max(np.max(j,axis=0)-j[i])<=.005)
        lineages.append(counts)
    def vec(k):
        return np.array([r[k] for r in lineages],dtype=int)
    def change(k,ds,a,b):
        return ratio(vec(a+k)-vec(b+k),vec(ds))
    totals = dict(sum(lineages,Counter()))
    result = {m:dict(true=int(vec(m+"_true").sum()),false=int(vec(m+"_false").sum()),near=int(vec(m+"_near").sum()),
                      protect=int(vec(m+"_protect").sum()),sensitivity=ratio(vec(m+"_true"),vec("positive")),
                      false_rate=ratio(vec(m+"_false"),vec("negative"))) for m in METHODS}
    totals["lineages_positive"] = int(np.count_nonzero(vec("positive")))
    return dict(counts=totals,arms=result,paired_recall_change=change("_true","positive",PAIRED,DIRECT),
                paired_false_change=change("_false","negative",PAIRED,DIRECT),by_lineage=[dict(c) for c in lineages])


def summarize():
    results = {}
    audited = Counter()
    for panel in MAIN_PANELS:
        groups = [[load_json(OUT/"scores"/name(rid,panel,r,o,c)) for r in range(4) for o in (0,1) for c in CAPS] for rid in EVAL_IDS]
        for g in groups:
            for row in g:
                audited.update(row["audit"])
        record = {}
        for src,arms in (("matched",METHODS),("autonomous",AUTO)):
            per_method = {}
            for m in arms:
                factors = groups[0][0][src][m]
                per_method[m] = {k:np.array([np.mean([row[src][m][k] for row in g if m in row[src]]) for g in groups]) for k in factors}
            table = {m:{k:estimate(x) for k,x in v.items()} for m,v in per_method.items()}
            paired_minus = {m:{k:estimate(x-per_method[m][k]) for k,x in per_method[PAIRED].items()} for m in arms if m!=PAIRED}
            record[src] = dict(table=table,paired_minus=paired_minus)
        diag = diagnostics(groups)
        comparisons = record["matched"]["paired_minus"]
        head,legacy = comparisons[DIRECT]["J"],comparisons["r11"]
        power = diag["counts"]["positive"]>=24 and diag["counts"]["lineages_positive"]>=8
        recall,fp = diag["paired_recall_change"],diag["paired_false_change"]
        recognition = bool(power and recall["ci"] is not None and fp["ci"] is not None and recall["mean"]>=.10
                           and recall["ci"][0]>0 and fp["ci"][1]<=.02)
        guards = {k:legacy[k]["ci"][0]>=-.02 for k in ("transfer","retention","acquire")}
        guards["avoidable"] = legacy["avoidable"]["ci"][1]<=.02
        record.update(diagnostic=diag,guards=guards,criteria=dict(power=power,recognition=recognition,
                      reading=head["mean"]>=.001 and head["ci"][0]>0,
                      adoption=legacy["J"]["mean"]>=.005 and legacy["J"]["ci"][0]>0 and
                      comparisons["r12"]["J"]["ci"][0]>=-.005 and all(guards.values())))
        results[panel] = record
    criteria = {k:all(r["criteria"][k] for r in results.values()) for k in ("power","recognition","reading","adoption")}
    assert audited["commits"]==64512 and audited["paid_labels"]==516096 and audited["state_snapshots"]==129024
    save_json(OUT/"summary.json",dict(panels=results,criteria=criteria,audit=dict(audited),readers=EVAL_IDS,
              matched_trajectories=3840,autonomous_trajectories=1536))


def run():
    device = configure()
    with worker_lock(OUT/".lock"):
        manifest = OUT/"design.json"
        seal(manifest,[ROOT/"CONFIRMACION.md",ROOT/"confirm_r13.py",ART/"complete.json",ROOT/"verify_r13.py",
                       ROOT/"analysis"/"verification_seal.json"])
        done = OUT/"complete.json"
        if done.exists():
            verify(load_json(done)["files"])
            print("Confirmación R13 verificada.",flush=True)
            return
        frozen = OUT/"decisions_seal.json"
        jobs = [(rid,panel,rep) for rep in range(4) for rid in EVAL_IDS for panel in MAIN_PANELS]
        if not frozen.exists():
            encode(sensor_roles("AB",PUBLIC),device)
            parallel(decide,jobs)
            seal(frozen,[manifest,*tree(OUT/"decisions"),*tree(OUT/"sensors")])
        verify(load_json(frozen)["files"])
        print("Confirmación: decisiones congeladas.",flush=True)
        private = sensor_roles("AB",("judge","advisor","witness"))
        encode(private,device)
        assert frozen.stat().st_mtime_ns<=min((OUT/"sensors"/r/(rid+".json")).stat().st_mtime_ns for r in private for rid in EVAL_IDS)
        parallel(assess,jobs)
        summarize()
        seal(done,tree(OUT))
        verify(load_json(done)["files"])
        print("Confirmación evaluada y verificada.",flush=True)


if __name__=="__main__":
    run()
