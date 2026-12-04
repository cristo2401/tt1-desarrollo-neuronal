"""Independent reproduction of fresh full-horizon effects, sensory predictions and protection rates."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

from active_r10 import LabelOracle
from analysis_r13 import name
from arena_r13 import (CAPS, EVAL_IDS, MAIN_PANELS, PUBLIC, ROOT, ancestry, judge, raw, schedule,
                       sensor_roles, series)
from campaign_r8 import seal
from confirm_r13 import BASE_REP, DIRECT, METHODS, OUT, PAIRED, banks, deploy
from development import Plan, menu, receipt
from experiment import verify
from followup_r12 import continue_path
from fork_r13 import other_future, reference_path
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from organism import Organism
from sklearn.metrics import average_precision_score, roc_auc_score
from train_r12 import WORKERS, configure
from trajectory_r12 import score
from verify_r8 import direct


def twins(rid):
    counts = Counter()
    ctl = deploy()
    panels = {}
    for panel in MAIN_PANELS:
        bank = banks(rid,tuple(sensor_roles(series(panel),(*PUBLIC,"judge","witness"))))
        env = schedule(rid,0,"EVAL",panel,BASE_REP,bank)
        judges = [judge(rid,0,"EVAL",panel,BASE_REP,bank,k,512) for k in ("judge","witness")]
        diag = Counter()
        for rep in (0,1):
            for order in (0,1):
                for cap in CAPS:
                    file = name(rid,panel,rep,order,cap)
                    rec = load_json(OUT/"decisions"/file)
                    ev = load_json(OUT/"scores"/file)
                    for t,(plan,case) in enumerate(zip(rec["probes"],ev["forks"],strict=True)):
                        assert plan["plans"]==case["plans"] and plan["choices"]==case["choices"]
                        js = np.asarray(case["j"])
                        protected = np.asarray([p["protect"] for p in plan["plans"]])
                        if protected.any():
                            gaps = [max(f[protected])-max(f[~protected]) for f in js.T]
                            positive,negative = min(gaps)>=.01,max(gaps)<=-.01
                            diag.update(positive=int(positive),negative=int(negative))
                            for m,i in plan["choices"].items():
                                diag[m+"_true"]+=int(protected[i] and positive)
                                diag[m+"_false"]+=int(protected[i] and negative)
                        counts["eligible_and_ineligible_states"]+=1
                        counts["checked_action_futures"]+=js.size
                        if (rep,order,cap)!=(0,0,2) or t not in (2,6,10):
                            continue
                        trace = rec["matched"][rec["parent"]]
                        parent = Organism.restore(trace[t-1]["post"])
                        supports,ref = reference_path(ctl.acquisition,env.events,cap)
                        assert supports==[receipt(val) for val in rec["public"]]
                        v = env.events[t]
                        fr = menu(ctl.acquisition,parent,t,v.stream.task,v.stream.memory,supports[t].presented(v.pool_x))
                        alt = other_future(ctl.acquisition,env,t,bank,supports,ref,cap)
                        for f,(events,paid) in enumerate(((env.events,supports),alt)):
                            for i,p in enumerate(fr.plans):
                                suffix = continue_path(parent,ctl.native.historic,events,paid,t,(p,fr.novel),"r11")
                                z = score(trace[:t]+suffix,cap,env.identities,judges[f])
                                np.testing.assert_allclose(z["metrics"]["J"],js[i,f],rtol=0,atol=1e-13)
                                counts["historic_scorer_replays"]+=1
        panels[panel] = dict(diag)
    return dict(counts=dict(counts),panels=panels)


@torch.inference_mode()
def raw_check(device):
    ctl = deploy()
    sources = ancestry()
    hits = Counter()
    max_error = 0.
    for group in range(6):
        ids,readers = readers_group(group,*sources,device)
        for rid,reader in zip(ids,readers,strict=True):
            for panel in MAIN_PANELS:
                roles = tuple(sensor_roles(series(panel),(*PUBLIC,"judge")))
                cache = banks(rid,roles)
                fresh = {}
                for role in roles:
                    fresh[role] = {}
                    for family,(x,y) in raw(rid,"confirmacion_"+role).items():
                        native = reader(family,x.to(device)).cpu().numpy()
                        actual = np.stack([native[y.numpy()==bit] for bit in (0,1)])
                        max_error = max(max_error,float(np.max(np.abs(actual-cache[role][family]))))
                        fresh[role][family] = actual
                s = schedule(rid,0,"EVAL",panel,BASE_REP,fresh)
                ext = judge(rid,0,"EVAL",panel,BASE_REP,fresh,"judge",512)
                previous = judge(rid,0,"EVAL",panel,BASE_REP,cache,"judge",512)
                trace = load_json(OUT/"decisions"/name(rid,panel,0,0,2))["autonomous"][PAIRED]
                model = Organism(2,"dynamic")
                for t,(v,row) in enumerate(zip(s.events,trace,strict=True)):
                    e = v.stream
                    oracle = LabelOracle(v.pool_y)
                    a = ctl.propose(model,t,e.task,e.memory,v.pool_x,oracle.request,PAIRED)
                    assert a.plan.pack()==row["plan"] and a.support.indices==oracle.ordered==row["indices"]
                    model = Organism.restore(row["post"])
                    hits["visits"]+=1
                for tag,(x,y) in ext.items():
                    cx,cy = previous[tag]
                    np.testing.assert_array_equal(cy,y)
                    np.testing.assert_array_equal(model.predict(tag,x)>0,direct(trace[-1]["post"],tag,cx)>0)
                    hits["predictions"]+=len(y)
    assert max_error<.001
    return dict(max_sensor_error=max_error,**hits)


def signal_diagnostics():
    # Secondary descriptive analysis of the original panel's public scores, threshold and rare outcomes.
    signals = [r for rid in EVAL_IDS for r in load_json(ROOT/"analysis"/"signals"/(rid+".json"))["rows"]]
    output = {}
    for panel in MAIN_PANELS:
        rows = [r for r in signals if r["panel"]==panel]
        values = np.array([r["actual"] for r in rows])
        robust = np.all(values>=.01,axis=1)
        adverse = np.all(values<=-.01,axis=1)
        bucket = {}
        for label in ("j_natural",DIRECT):
            observed = [r["signals"][label] for r in rows]
            margin = [p["gap"] for p in observed]
            free = np.asarray([p["zero_protect"] for p in observed])
            bucket[label] = dict(auc=float(roc_auc_score(robust,margin)),average_precision=float(average_precision_score(robust,margin)),
                                 zero_margin_true=int(np.count_nonzero(free&robust)),zero_margin_false=int(np.count_nonzero(free&adverse)))
        output[panel] = dict(eligible=len(rows),positive=int(robust.sum()),negative=int(adverse.sum()),arms=bucket)
    return output


def run():
    device = configure()
    dest = ROOT/"analysis"
    with worker_lock(dest/".confirm_audit.lock"):
        final = dest/"confirmacion_verificada.json"
        if final.exists():
            verify(load_json(final)["files"])
            print("Auditoría de confirmación verificada.",flush=True)
            return
        for f in (OUT/"design.json",OUT/"decisions_seal.json",OUT/"complete.json",dest/"verification_seal.json"):
            verify(load_json(f)["files"])
        official = load_json(OUT/"summary.json")
        with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as pool:
            readers = list(pool.map(twins,EVAL_IDS))
        total = Counter()
        for row in readers:
            total.update(row["counts"])
        assert total["eligible_and_ineligible_states"]==4608
        for p in MAIN_PANELS:
            d = Counter()
            for row in readers:
                d.update(row["panels"][p])
            diag = official["panels"][p]["diagnostic"]
            assert diag["counts"]["positive"]==d["positive"] and diag["counts"]["negative"]==d["negative"]
            assert all(diag["arms"][m][g]==d[m+"_"+g] for m in METHODS for g in ("true","false"))
        raw_data = raw_check(device)
        info = dest/"auditoria_confirmacion.json"
        save_json(info,dict(counts=dict(total),raw=raw_data,original_signal=signal_diagnostics(),per_reader=readers))
        seal(final,[info,ROOT/"verify_confirm.py",OUT/"complete.json",dest/"verification_seal.json"])
        print(dict(twins=total,raw=raw_data),flush=True)


if __name__=="__main__":
    run()
