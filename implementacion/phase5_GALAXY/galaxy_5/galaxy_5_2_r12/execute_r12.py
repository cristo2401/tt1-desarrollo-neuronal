"""Calibrate on separate parents, seal all commitments, then open the prospective judges."""
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from campaign_r8 import seal, tree
import controlled_r12
from development import Plan, common_support, menu, receipt
from experiment import verify
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from organism import Organism
from policy_r12 import DevelopmentController, KINDS, MARGINS, SIMPLE
from report_r12 import stem, summarize
from run_r10 import fingerprint
from train_r12 import configure, parallel, run as train
from persistence_r12 import EVAL_ARMS, decision_index, score, trajectory, validate_export
from twins_r12 import fork
from world_r12 import (ART,CAL_IDS,CAPS,EVAL_IDS,PANELS,PUBLIC,ROOT,banks_for,design,encode,judge_for,
                       sensor_roles,world)

DESIGN_FILES = ("EVALUATION.md","trajectory_r12.py","controlled_r12.py","report_r12.py","campaign.py","test_r12.py")


@lru_cache(maxsize=2)
def policy(calibrated):
    return DevelopmentController.load(calibrated=calibrated)


@lru_cache(maxsize=2)
def banks(rid,roles):
    return banks_for(rid,roles)


def file_set(ids,roles):
    return [p for role in roles for rid in ids for p in (ART/"sensors"/role).glob(rid+".*")]


def calibrate(job):
    rid,rep = job
    path = ART/"calibration"/f"{rid}_{rep}.json"
    if path.exists():
        load_json(path)
        return
    ctl = policy(False)
    bank = banks(rid,tuple(sensor_roles("A",(*PUBLIC,"cal"))))
    payload = []
    for order in (0,1):
        env,identity = world(rid,order,"CAL","main",bank,rep)
        judge = judge_for(rid,order,"CAL","main",bank,"cal",rep)
        for cap in CAPS:
            paid = common_support(ctl.acquisition,env,cap)
            for method in (*SIMPLE,"long","short"):
                configs = [dict(kind=k,margin=m) for k in KINDS for m in MARGINS] if method in ("long","short") else [None]
                for config in configs:
                    tr = trajectory(ctl,env,cap,method,paid,config)
                    payload.append(dict(method=method,config=config,order=order,capacity=cap,
                                        metrics=score(tr,cap,identity,judge)["metrics"]))
    save_json(path,dict(reader=rid,rep=rep,rows=payload))


def select():
    rows = [v for rid in CAL_IDS for rep in range(3) for v in load_json(ART/"calibration"/f"{rid}_{rep}.json")["rows"]]
    def measures(m,c):
        z = [r["metrics"] for r in rows if r["method"]==m and r["config"]==c]
        assert len(z)==len(CAL_IDS)*3*2*len(CAPS)
        return {k:float(np.mean([s[k] for s in z])) for k in z[0]}
    eps = .02
    base = measures("r11",None)
    def rank(z):
        return (all(z[k]>=base[k]-eps for k in ("transfer","retention","acquire")),z["J"])
    simple = {m:measures(m,None) for m in SIMPLE}
    result = dict(simple=max(SIMPLE,key=lambda m:rank(simple[m])),simple_table=simple,grid={})
    grid = [dict(kind=k,margin=m) for k in KINDS for m in MARGINS]
    for method in ("long","short"):
        scores = [measures(method,c) for c in grid]
        result[method] = grid[max(range(len(grid)),key=lambda i:rank(scores[i]))]
        result["grid"][method] = [dict(config=c,metrics=z) for c,z in zip(grid,scores,strict=True)]
    save_json(ART/"selection.json",result)


def decide(job):
    rid,panel = job
    ctl = policy(True)
    bank = banks(rid,tuple(sensor_roles("AB",PUBLIC)))
    for order in (0,1):
        env,_ = world(rid,order,"EVAL",panel,bank)
        for cap in CAPS:
            path = ART/"decisions"/stem(rid,panel,order,cap)
            if path.exists():
                load_json(path)
                continue
            paid = common_support(ctl.acquisition,env,cap)
            matched = {m:trajectory(ctl,env,cap,m,paid) for m in EVAL_ARMS}
            auto = {}
            if panel in ("main","replica"):
                auto = {m:trajectory(ctl,env,cap,m) for m in ("long","r11")}
                if auto["r11"]!=matched["r11"]:
                    raise ValueError("mismatch with the reference's own acquisition")
            save_json(path,dict(reader=rid,panel=panel,order=order,cap=cap,stream=fingerprint(env),public=[asdict(s) for s in paid],
                                matched=matched,autonomous=auto))


def fixture_decide(rid):
    path = ART/"fixtures"/(rid+".json")
    if path.exists():
        load_json(path)
        return
    bank = banks(rid,controlled_r12.PUBLIC_ROLES)
    save_json(path,dict(reader=rid,rows=controlled_r12.options(rid,bank,policy(True))))


def score_life(job):
    rid,panel = job
    ctl = policy(True)
    bank = banks(rid,tuple(sensor_roles("AB",(*PUBLIC,"judge","advisor"))))
    for order in (0,1):
        env,identities = world(rid,order,"EVAL",panel,bank)
        judge = judge_for(rid,order,"EVAL",panel,bank,"judge")
        advisor = judge_for(rid,order,"EVAL",panel,bank,"advisor",size=256)
        for cap in CAPS:
            name = stem(rid,panel,order,cap)
            target = ART/"scores"/name
            if target.exists():
                load_json(target)
                continue
            record = load_json(ART/"decisions"/name)
            assert record["stream"]==fingerprint(env)
            payload = {key:{m:score(tr,cap,identities,judge,advisor) for m,tr in record[key].items()}
                       for key in ("matched","autonomous")}
            forks = []
            if panel in ("main","replica") and order==0:
                paid = [receipt(v) for v in record["public"]]
                model = Organism(cap,"dynamic")
                for t,(v,s) in enumerate(zip(env,record["matched"]["long"],strict=True)):
                    e = v.stream
                    frame = menu(ctl.acquisition,model,t,e.task,e.memory,paid[t].presented(v.pool_x))
                    choices = {m:decision_index(ctl,frame,m) for m in EVAL_ARMS}
                    assert frame.plans[choices["long"]]==Plan.unpack(s["plan"])
                    outcomes = [fork(ctl.acquisition,model,p,t,env,paid,judge).tolist() for p in frame.plans]
                    forks.append(dict(plans=[p.pack() for p in frame.plans],choices=choices,outcomes=outcomes,horizon=min(2,len(env)-1-t)))
                    model = Organism.restore(s["post"])
            save_json(target,dict(stream=record["stream"],**payload,forks=forks))


def fixture_score(rid):
    path = ART/"fixture_scores"/(rid+".json")
    if path.exists():
        load_json(path)
        return
    bank = banks(rid,(*controlled_r12.PUBLIC_ROLES,"C_judge"))
    items = load_json(ART/"fixtures"/(rid+".json"))["rows"]
    save_json(path,dict(reader=rid,rows=controlled_r12.score(rid,bank,policy(True),items)))


def run():
    train()
    device = configure()
    with worker_lock(ART/".external.lock"):
        fitted = ART/"fit_seal.json"
        analysis = ART/"evaluation_design.json"
        seal(analysis,[fitted,*(ROOT/f for f in DESIGN_FILES)])
        completed = ART/"complete.json"
        if completed.exists():
            verify(load_json(completed)["files"])
            print("R12 completa y verificada.",flush=True)
            return
        selection = ART/"selection_seal.json"
        if not selection.exists():
            roles = sensor_roles("A",(*PUBLIC,"cal"))
            encode(CAL_IDS,roles,device)
            parallel(calibrate,[(rid,rep) for rid in CAL_IDS for rep in range(3)])
            select()
            seal(selection,[analysis,fitted,ART/"selection.json",*tree(ART/"calibration"),*file_set(CAL_IDS,roles)])
        verify(load_json(selection)["files"])
        print("CAL: comparadores, márgenes y estimadores fijados.",flush=True)
        jobs = [(rid,panel) for rid in EVAL_IDS for panel in PANELS]
        commitments = ART/"decisions_seal.json"
        if not commitments.exists():
            roles = [*sensor_roles("AB",PUBLIC),*controlled_r12.PUBLIC_ROLES]
            encode(EVAL_IDS,roles,device)
            parallel(decide,jobs)
            parallel(fixture_decide,EVAL_IDS)
            seal(commitments,[selection,*tree(ART/"decisions"),*tree(ART/"fixtures"),*file_set(EVAL_IDS,roles)])
        verify(load_json(commitments)["files"])
        print("EVAL: todas las decisiones selladas. Se abren los jueces.",flush=True)
        roles = [*sensor_roles("AB",("judge","advisor")),"C_judge"]
        encode(EVAL_IDS,roles,device)
        parallel(score_life,jobs)
        parallel(fixture_score,EVAL_IDS)
        summarize()
        seal(completed,tree(ART))
        verify(load_json(completed)["files"])
        print("R12 completa y verificada.",flush=True)


if __name__=="__main__":
    validate_export()
    run()
