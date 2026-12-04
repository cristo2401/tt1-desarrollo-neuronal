"""Freeze calibration, then every external decision, before creating external judges."""
from dataclasses import asdict
from functools import lru_cache
from itertools import product

import numpy as np

from analysis_r13 import AUTO,name,repeats,summarize
from arena_r13 import (ART,CAL_IDS,CAPS,EVAL_IDS,MAIN_PANELS,PANELS,PUBLIC,ROOT,banks_for,encode,
                       flags,judge,schedule,sensor_files,sensor_roles)
from campaign_r8 import seal,tree
from development import Plan,menu,receipt
from experiment import verify
from fork_r13 import judge_actions,other_future,prefix_step,reference_path
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from organism import Organism
from policy_r13 import ARMS,CELLS,FORMS,KINDS,PRIMARY,RATIOS,REFERENCES,deployed
from rollout_r13 import score,trace_indices,trajectories
from run_r10 import fingerprint
from train_r12 import configure,parallel
from train_r13 import run as train

GRID = [dict(kind=k,form=f,ratio=r) for k,f,r in product(KINDS,FORMS,RATIOS)]
SOURCE = ("campaign.py","rollout_r13.py","analysis_r13.py","test_r13.py")


@lru_cache(maxsize=2)
def banks(rid,roles):
    return banks_for(rid,roles)


def calibrate(job):
    rid,rep = job
    path = ART/"calibration"/f"{rid}_{rep}.json"
    if path.exists():
        load_json(path)
        return
    ctl = deployed(False)
    bank = banks(rid,tuple(sensor_roles("A",(*PUBLIC,"cal"))))
    assignments = {m:(m,None) for m in REFERENCES}
    assignments.update({f"{cell}_{i}":(cell,cfg) for i,cfg in enumerate(GRID) for cell in CELLS})
    metrics = []
    for order in (0,1):
        s = schedule(rid,order,"CAL","main",rep,bank)
        panel = judge(rid,order,"CAL","main",rep,bank,"cal",512)
        for cap in CAPS:
            paid,_ = reference_path(ctl.acquisition,s.events,cap)
            tracks = trajectories(ctl,s.events,cap,assignments,paid)
            values = {key:score(tr,cap,s.identities,panel)["metrics"] for key,tr in tracks.items()}
            metrics.append(dict(order=order,cap=cap,arms=values))
    save_json(path,dict(reader=rid,rep=rep,rows=metrics))


def select():
    rows = [v["arms"] for rid in CAL_IDS for rep in range(3) for v in load_json(ART/"calibration"/f"{rid}_{rep}.json")["rows"]]
    assert len(rows)==48
    means = {arm:{k:float(np.mean([r[arm][k] for r in rows])) for k in row} for arm,row in rows[0].items()}
    possibilities = []
    for i,config in enumerate(GRID):
        vals = {cell:means[f"{cell}_{i}"] for cell in CELLS}
        eligible = sum(all(z[k]>=means["r11"][k]-.02 for k in ("transfer","retention","acquire")) for z in vals.values())
        mean_j = float(np.mean([z["J"] for z in vals.values()]))
        possibilities.append(dict(configuration=config,cells=vals,eligible=eligible,mean_J=mean_j))
    best = max(possibilities,key=lambda row:(row["eligible"],row["mean_J"]))
    save_json(ART/"selection.json",dict(configuration=best["configuration"],primary=PRIMARY,grid=possibilities,
                                         references={m:means[m] for m in REFERENCES}))


def selected_parent(rep,order,cap):
    return "r11" if (rep+order+cap)%2==0 else "r12"


def decide(job):
    rid,panel,rep = job
    ctl = deployed()
    bank = banks(rid,tuple(sensor_roles("AB",PUBLIC)))
    methods = {m:(m,None) for m in ARMS}
    for order in (0,1):
        s = schedule(rid,order,"EVAL",panel,rep,bank)
        for cap in CAPS:
            path = ART/"decisions"/name(rid,panel,rep,order,cap)
            if path.exists():
                load_json(path)
                continue
            paid,_ = reference_path(ctl.acquisition,s.events,cap)
            matched = trajectories(ctl,s.events,cap,methods,paid)
            autonomous,probes = {},[]
            parent = None
            if panel in MAIN_PANELS and rep<2:
                autonomous = trajectories(ctl,s.events,cap,{m:(m,None) for m in AUTO})
                assert autonomous["r11"]==matched["r11"]
                parent = selected_parent(rep,order,cap)
                probes = trace_indices(ctl,s.events,cap,paid,matched[parent])
            save_json(path,dict(reader=rid,panel=panel,rep=rep,order=order,capacity=cap,stream=fingerprint(s.events),
                      public=[asdict(x) for x in paid],matched=matched,autonomous=autonomous,diagnostic_parent=parent,probes=probes))


def score_job(job):
    rid,panel,rep = job
    ctl = deployed()
    bank = banks(rid,tuple(sensor_roles("AB",(*PUBLIC,"judge","advisor","witness"))))
    for order in (0,1):
        s = schedule(rid,order,"EVAL",panel,rep,bank)
        external = judge(rid,order,"EVAL",panel,rep,bank,"judge",512)
        advisor = judge(rid,order,"EVAL",panel,rep,bank,"advisor",256)
        witness = judge(rid,order,"EVAL",panel,rep,bank,"witness",512)
        for cap in CAPS:
            filename = name(rid,panel,rep,order,cap)
            target = ART/"scores"/filename
            if target.exists():
                load_json(target)
                continue
            rec = load_json(ART/"decisions"/filename)
            assert rec["stream"]==fingerprint(s.events)
            result = {key:{m:score(tr,cap,s.identities,external,advisor) for m,tr in rec[key].items()}
                     for key in ("matched","autonomous")}
            forks = []
            if rec["probes"]:
                paid,refs = reference_path(ctl.acquisition,s.events,cap)
                assert [asdict(x) for x in paid]==rec["public"]
                parent = rec["matched"][rec["diagnostic_parent"]]
                m,prefix = Organism(cap,"dynamic"),np.zeros((2,5))
                gates = flags(s.sequence,s.identities)
                for t,(v,committed) in enumerate(zip(s.events,rec["probes"],strict=True)):
                    e = v.stream
                    fr = menu(ctl.acquisition,m,t,e.task,e.memory,paid[t].presented(v.pool_x))
                    assert [p.pack() for p in fr.plans]==committed["plans"]
                    alternative = other_future(ctl.acquisition,s,t,bank,paid,refs,cap)
                    outcomes = judge_actions(ctl.acquisition,m,fr,t,[(s.events,paid),alternative],[external,witness],prefix,s.identities)
                    forks.append(dict(**committed,outcomes=outcomes.tolist()))
                    chosen = Plan.unpack(parent[t]["plan"])
                    assert chosen==fr.plans[committed["choices"][rec["diagnostic_parent"]]]
                    prefix+=prefix_step(m,chosen,t,e,gates[t],[external,witness])
                    assert m.snapshot()==parent[t]["post"]
            save_json(target,dict(capacity=cap,stream=rec["stream"],**result,forks=forks))


def run():
    train()
    device = configure()
    with worker_lock(ART/".campaign.lock"):
        fitted = ART/"fit_seal.json"
        design = ART/"evaluation_design.json"
        seal(design,[fitted,*(ROOT/f for f in SOURCE)])
        complete = ART/"complete.json"
        if complete.exists():
            verify(load_json(complete)["files"])
            print("R13 completa y verificada.",flush=True)
            return
        selection = ART/"selection_seal.json"
        if not selection.exists():
            roles = sensor_roles("A",(*PUBLIC,"cal"))
            encode(CAL_IDS,roles,device)
            parallel(calibrate,[(r,p) for r in CAL_IDS for p in range(3)])
            select()
            seal(selection,[fitted,design,ART/"selection.json",*tree(ART/"calibration"),*sensor_files(CAL_IDS,roles)])
        verify(load_json(selection)["files"])
        print("CAL: configuración común fijada.",flush=True)
        jobs = [(rid,panel,rep) for rep in range(4) for rid in EVAL_IDS for panel in PANELS if rep in repeats(panel)]
        decision = ART/"decisions_seal.json"
        if not decision.exists():
            roles = sensor_roles("AB",PUBLIC)
            encode(EVAL_IDS,roles,device)
            parallel(decide,jobs)
            seal(decision,[selection,*tree(ART/"decisions"),*sensor_files(EVAL_IDS,roles)])
        verify(load_json(decision)["files"])
        print("EVAL: compromisos y diagnósticos congelados.",flush=True)
        private = sensor_roles("AB",("judge","advisor","witness"))
        encode(EVAL_IDS,private,device)
        parallel(score_job,jobs)
        summarize()
        seal(complete,tree(ART))
        verify(load_json(complete)["files"])
        print("R13 completa y verificada.",flush=True)


if __name__=="__main__":
    run()
