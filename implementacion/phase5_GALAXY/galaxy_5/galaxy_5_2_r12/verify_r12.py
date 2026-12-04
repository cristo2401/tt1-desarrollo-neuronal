"""Reconstruct the phenotype with an independent update; audit lineage statistics and controllers."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

from active_r10 import LabelOracle, Support
from campaign_r8 import seal
from controlled_r12 import PUBLIC_ROLES, prepare, request
from development import Plan, menu, receipt
from experiment import verify
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from organism import Organism
from policy_r12 import DevelopmentController
from report_r12 import stem
from run_r10 import fingerprint
from stats_r8 import ci
from stop_r11 import StoppingController
from train_r12 import WORKERS, configure
from trajectory_r12 import EVAL_ARMS, decision_index
from twins_r12 import fork
from verify_r8 import direct
from world_r12 import (ART,CAPS,EVAL_IDS,PANELS,PUBLIC,ROOT,ancestry,banks_for,judge_for,raw,
                       sensor_roles,series,world)


def same_state(model,snapshot):
    measured = model.snapshot()
    for field in ("capacity","kind","serial","cold","routes","touched"):
        assert measured[field]==snapshot[field]
    np.testing.assert_allclose(model.common,snapshot["common"],rtol=1e-11,atol=1e-12)
    assert set(measured["live"])==set(snapshot["live"])
    for k,value in measured["live"].items():
        np.testing.assert_allclose(value,snapshot["live"][k],rtol=1e-11,atol=1e-12)


def independently_train(model,plan,e,t):
    """Use a direct linear solve for each gradient rather than the cached transform in deployment."""
    model.apply(plan.action,e.task,t)
    source = model.routes[e.task]
    mx,_,mt = e.memory
    past = mt!=e.task
    penalty = None
    if plan.protect and past.any():
        shared = np.array([model.routes.get(int(k))==source for k in mt[past]])
        jacobian = np.column_stack((mx[past],mx[past]*shared[:,None]))
        penalty = np.eye(16)+12*(jacobian.T@jacobian)/sum(past)
    for step in range(len(e.current_y)):
        x,y = e.current_x[step],e.current_y[step]
        rx,ry,rt = e.replay_x[step],e.replay_y[step],e.replay_tags[step]
        current_error = x[:,1]+x@(model.common+model.live[source])-y
        replay_error = rx[:,1]+rx@model.common-ry
        locations = [model.routes.get(int(tag)) for tag in rt]
        for k in set(locations)-{None}:
            mask = np.array([v==k for v in locations])
            replay_error[mask] += rx[mask]@model.weights(k)
        same = np.array([v==source for v in locations])
        gradient = x.T@current_error
        count = len(y)+len(ry)
        delta = np.r_[-.09*(gradient+rx.T@replay_error),-.36*(gradient+rx[same].T@replay_error[same])]/count
        if penalty is not None:
            delta = np.linalg.solve(penalty,delta)
        model.common = model.common+delta[:8]
        model.live[source] = model.live[source]+delta[8:]
        if step==3:
            yield model
    yield model


def ratio(snapshot,tag,judge):
    x,y = judge[tag]
    return int(np.count_nonzero((direct(snapshot,tag,x)>0)==(y>0)))/len(y)


def audit_trajectory(ctl,arm,source,track,reported,cap,events,ids,receipts,judge,advisor,repeat,counts):
    model = Organism(cap,"dynamic")
    seen,functions = set(),set()
    alias_scores,early,acquire,growth,avoidable = [],[],[],[],[]
    for t,(v,s,row) in enumerate(zip(events,track,reported["rows"],strict=True)):
        e = v.stream
        tag = e.task
        plan = Plan.unpack(s["plan"])
        ix,y = s["indices"],s["labels"]
        assert plan.action in model.actions() and len(set(ix))==8 and ix[:4]==[0,1,2,3]
        assert np.array_equal(v.pool_y[ix],y) and tag==s["task"]==row["task"]
        assert not plan.protect or plan.action.op in ("reuse","wake") and np.any(e.memory[2]!=tag)
        if source=="matched":
            assert (ix,y)==(receipts[t].indices,receipts[t].labels)
        if repeat:
            if source=="matched":
                f = menu(ctl.acquisition,model,t,tag,e.memory,receipts[t].presented(v.pool_x))
                assert f.plans[decision_index(ctl,f,arm)]==plan and f.novel==s["novel"]
            else:
                oracle = LabelOracle(v.pool_y)
                def bounded(indices):
                    assert len(oracle.ordered)+len(indices)<=8
                    return oracle.request(indices)
                ans = ctl.propose(model,t,tag,e.memory,v.pool_x,bounded,arm)
                assert ans.plan==plan and ans.support.indices==ix and oracle.ordered==ix and ans.rejects_branches==s["novel"]
            counts["live_reselections"]+=1
        available = None
        if model.touched:
            ax,ay = advisor[tag]
            x,actual_y = judge[tag]
            ws = [model.common+model.weights(k) for k in sorted(model.touched)]
            scores = [np.mean((ax[:,1]+ax@w>0)==(ay>0)) for w in ws]
            best = ws[int(np.argmax(scores))]
            available = float(np.mean((x[:,1]+x@best>0)==(actual_y>0)))
        assert available==row["available"]
        before = model.clone()
        before.apply(plan.action,tag,t)
        arrival = ratio(before.snapshot(),tag,judge)
        iterator = independently_train(model,plan,e,t)
        same_state(next(iterator),s["fourth"])
        same_state(next(iterator),s["post"])
        fourth,learned = ratio(s["fourth"],tag,judge),ratio(s["post"],tag,judge)
        first = tag not in seen
        alias = first and ids[tag] in functions
        avoid = bool((available or 0.)>=.90 and plan.kind=="grow")
        assert (arrival,fourth,learned,first,alias,avoid)==(row["arrival"],row["early"],row["learned"],row["first"],row["alias"],row["avoid"])
        if first:
            early.append(fourth)
            acquire.append(learned)
        if alias:
            alias_scores.append(arrival)
        avoidable.append(avoid)
        growth.append(plan.kind=="grow")
        seen.add(tag)
        functions.add(ids[tag])
        model = Organism.restore(s["post"])
        counts["commits"]+=1
        counts["paid_labels"]+=len(ix)
        counts["state_snapshots"]+=2
        counts["accuracy_counts"]+=3
    old = {str(k):ratio(track[-1]["post"],k,judge) for k in seen-{tag}}
    assert old==reported["final"]
    counts["accuracy_counts"]+=len(old)
    z = dict(transfer=np.mean(alias_scores),retention=np.mean(list(old.values())),early=np.mean(early),
             acquire=np.mean(acquire),grow=np.mean(growth),avoidable=np.mean(avoidable))
    z["J"] = .30*z["transfer"]+.35*z["retention"]+.20*z["early"]+.15*z["acquire"]-.015*z["grow"]
    for k,val in z.items():
        np.testing.assert_allclose(val,reported["metrics"][k],rtol=0,atol=1e-13)
    return z


def verify_reader(rid):
    ctl,original = DevelopmentController.load(),StoppingController.load()
    banks = banks_for(rid,sensor_roles("AB",(*PUBLIC,"judge","advisor")))
    counts = Counter()
    contrasts = {}
    for panel in PANELS:
        differences = []
        for order in (0,1):
            env,identities = world(rid,order,"EVAL",panel,banks)
            judge = judge_for(rid,order,"EVAL",panel,banks,"judge")
            advisor = judge_for(rid,order,"EVAL",panel,banks,"advisor",size=256)
            for cap in CAPS:
                name = stem(rid,panel,order,cap)
                rec = load_json(ART/"decisions"/name)
                scores = load_json(ART/"scores"/name)
                assert fingerprint(env)==rec["stream"]==scores["stream"]
                paid = [receipt(s) for s in rec["public"]]
                model = Organism(cap,"dynamic")
                for t,(v,stage) in enumerate(zip(env,rec["matched"]["r11"],strict=True)):
                    e = v.stream
                    prior = original.propose(model,t,e.task,e.memory,v.pool_x,LabelOracle(v.pool_y).request,"fixed8")
                    assert prior.indices==paid[t].indices and prior.labels==paid[t].labels and Plan(prior.action)==Plan.unpack(stage["plan"])
                    model = Organism.restore(stage["post"])
                    counts["r11_parity"]+=1
                measured = {}
                for source in ("matched","autonomous"):
                    for arm,track in rec[source].items():
                        z = audit_trajectory(ctl,arm,source,track,scores[source][arm],cap,env,identities,paid,judge,advisor,
                                             panel in ("main","replica") and order==0 and cap==2,counts)
                        if source=="matched":
                            measured[arm] = z
                differences.append({arm:{k:measured["long"][k]-v for k,v in m.items()} for arm,m in measured.items() if arm!="long"})
                if scores["forks"]:
                    assert len(scores["forks"])==12
                    for t,r in enumerate(scores["forks"]):
                        counts["lifecycle_twin_outcomes"] += len(r["plans"])
                        if order==0 and cap==2 and t in (0,5,10):
                            m = Organism.restore(rec["matched"]["long"][t-1]["post"]) if t else Organism(2,"dynamic")
                            for opt,expected in zip(r["plans"],r["outcomes"],strict=True):
                                actual = fork(ctl.acquisition,m,Plan.unpack(opt),t,env,paid,judge)
                                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-13)
                                counts["replayed_lifecycle_twins"]+=1
        contrasts[panel] = {name:{k:float(np.mean([d[name][k] for d in differences])) for k in m} for name,m in differences[0].items()}
    fixture = load_json(ART/"fixtures"/(rid+".json"))["rows"]
    fscore = load_json(ART/"fixture_scores"/(rid+".json"))["rows"]
    bank = banks_for(rid,(*PUBLIC_ROLES,"C_judge"))
    assert len(fixture)==len(fscore)==160
    for rec,r in zip(fixture,fscore,strict=True):
        assert all(rec[k]==r[k] for k in ("choices","plans","novel","count","rep","j"))
        counts["fixture_requests"]+=1
        counts["fixture_policy_choices"]+=len(r["choices"])
        counts["fixture_twin_outcomes"]+=len(r["plans"])
        if r["rep"]==0:
            c,j = r["count"],r["j"]
            m,b,known,rules = prepare(rid,0,c,bank)
            env,tasks = request(rid,0,c,j,bank,b,known,rules)
            paid = [Support(**item) for item in rec["receipts"]]
            fr = menu(ctl.acquisition,m,c,3,env[0].stream.memory,paid[0].presented(env[0].pool_x))
            assert [p.pack() for p in fr.plans]==rec["plans"] and fr.novel==rec["novel"]
            assert all(decision_index(ctl,fr,arm)==r["choices"][arm] for arm in EVAL_ARMS)
            from arena_r9 import make
            from world_r12 import rng
            outside = {key:make(bank["C_judge"],spec,512,rng("controlled judge",rid,0,c,key)) for key,spec in tasks.items()}
            for p,y in zip(fr.plans,r["outcomes"],strict=True):
                np.testing.assert_allclose(fork(ctl.acquisition,m,p,c,env,paid,outside,start=c),y,rtol=0,atol=1e-13)
                counts["replayed_fixture_twins"]+=1
    return dict(reader=rid,counts=dict(counts),contrasts=contrasts)


@torch.inference_mode()
def verify_raw(device):
    ctl = DevelopmentController.load()
    library,selected = ancestry()
    records = []
    for group in range(6):
        ids,readers = readers_group(group,library,selected,device)
        for rid,reader in zip(ids,readers,strict=True):
            for panel in ("main","replica"):
                roles = sensor_roles(series(panel),(*PUBLIC,"judge"))
                cached = banks_for(rid,roles)
                fresh = {}
                error = 0.
                for role in roles:
                    fresh[role] = {}
                    for family,(x,y) in raw(rid,role).items():
                        z = reader(family,x.to(device)).cpu().numpy()
                        fresh[role][family] = np.stack([z[y.numpy()==i] for i in (0,1)])
                        error = max(error,float(np.abs(fresh[role][family]-cached[role][family]).max()))
                assert error<.001
                env,_ = world(rid,0,"EVAL",panel,fresh)
                judge = judge_for(rid,0,"EVAL",panel,fresh,"judge")
                old = judge_for(rid,0,"EVAL",panel,cached,"judge")
                record = load_json(ART/"decisions"/stem(rid,panel,0,2))["autonomous"]["long"]
                m = Organism(2,"dynamic")
                actions = indices = flips = 0
                for t,(v,s) in enumerate(zip(env,record,strict=True)):
                    e = v.stream
                    answer = ctl.propose(m,t,e.task,e.memory,v.pool_x,LabelOracle(v.pool_y).request)
                    actions+=int(answer.plan!=Plan.unpack(s["plan"]))
                    indices+=int(answer.support.indices!=s["indices"])
                    m=Organism.restore(s["post"])
                for tag,(x,y) in judge.items():
                    cx,cy = old[tag]
                    assert np.array_equal(y,cy)
                    flips += int(np.count_nonzero((m.predict(tag,x)>0)!=(direct(record[-1]["post"],tag,cx)>0)))
                records.append(dict(reader=rid,panel=panel,max_sensor_error=error,visits=12,classes=3072,
                                    different_actions=actions,different_indices=indices,different_classes=flips))
    return records


def run():
    device = configure()
    out = ROOT/"analysis"
    with worker_lock(out/".audit.lock"):
        manifests = ["protocol","fit_seal","evaluation_design","selection_seal","decisions_seal","export_amendment","complete"]
        for name in manifests:
            verify(load_json(ART/(name+".json"))["files"])
        selection, sealed = ART/"selection_seal.json",ART/"decisions_seal.json"
        assert selection.stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in (ART/"decisions").glob("*.json"))
        assert sealed.stat().st_mtime_ns<=min(p.stat().st_mtime_ns for role in ("A_judge","B_judge","A_advisor","B_advisor","C_judge")
                                              for p in (ART/"sensors"/role).glob("*.json") if p.stem in EVAL_IDS)
        with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as pool:
            lineages = list(pool.map(verify_reader,EVAL_IDS))
        summary = load_json(ART/"summary.json")
        for panel in PANELS:
            for method,metrics in lineages[0]["contrasts"][panel].items():
                for k in metrics:
                    est = ci([r["contrasts"][panel][method][k] for r in lineages])
                    official = summary["panels"][panel]["contrasts"][method][k]
                    np.testing.assert_allclose([est["mean"],*est["ci"]],[official["mean"],*official["ci"]],rtol=0,atol=1e-13)
        counts = Counter()
        for row in lineages:
            counts.update(row["counts"])
        raw_data = verify_raw(device)
        raw_total = {k:sum(r[k] for r in raw_data) for k in ("visits","classes","different_actions","different_indices","different_classes")}
        path = out/"verification.json"
        save_json(path,dict(counts=dict(counts),raw_counts=raw_total,raw=raw_data,lineages=lineages))
        seal(out/"verification_seal.json",[path,ROOT/"verify_r12.py",ART/"complete.json",ART/"export_amendment.json"])
        print(dict(counts=counts,raw=raw_total),flush=True)


if __name__=="__main__":
    run()
