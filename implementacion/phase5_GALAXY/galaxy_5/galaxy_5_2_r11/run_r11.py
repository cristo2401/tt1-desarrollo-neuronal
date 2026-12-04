"""Seal training and calibration, commit both cohorts' real spending, then open the outside panels."""
import platform

import numpy as np
import torch

from arena_r11 import ART, CAPACITIES, REGIMES, ROOT, R10, banks_for, design, encode, environment, files_for, outside, rng, roles
from campaign_r8 import parallel, seal, tree
from experiment import verify
from learn_r11 import CORE, KINDS, SCALES, fit_stoppers, teacher_worker
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from report_r11 import filename, score_worker, summarize
from run_r10 import fingerprint
from stop_r11 import FIXED, StoppingController, score, trajectory
from streams import CAL_IDS, EVAL_IDS, FIT_IDS, ancestry
from triads_r11 import ROLES as TRIO_ROLES, worker as trio_worker

SOURCES = ("PROTOCOL.md","run.sh","arena_r11.py","decision_r11.py","learn_r11.py","stop_r11.py",
           "report_r11.py","triads_r11.py","run_r11.py","test_r11.py")


def calibration_worker(rid):
    path = ART/"calibration"/(rid+".json")
    if path.exists():
        load_json(path)
        return rid
    banks = banks_for(rid,roles("A",(*CORE,"cal")))
    policy = StoppingController.load(calibrated=False)
    result = []
    for rep in range(3):
        for o in (0,1):
            env = environment(rid,o,"CAL","main",banks,rep)
            judge = outside(rid,o,"CAL","main",banks,"cal",512,rep)
            origins = design(rid,o,"CAL","main",rep)[2]
            for cap in CAPACITIES:
                for m in (*FIXED,"confidence",*KINDS):
                    grid = SCALES if m in KINDS else (1.,)
                    for scale in grid:
                        tr = trajectory(policy,env,cap,m,scale=scale)
                        z = score(tr,judge,origins)["metrics"]
                        result.append(dict(rep=rep,order=o,cap=cap,method=m,scale=scale,metrics=z))
    save_json(path,dict(rows=result))
    return rid


def select():
    all_rows = [r for rid in CAL_IDS for r in load_json(ART/"calibration"/(rid+".json"))["rows"]]
    keys = ("transfer","retention","acquire","net","labels")
    def measures(method,scale):
        rows = [r["metrics"] for r in all_rows if r["method"]==method and r["scale"]==scale]
        return {k:float(np.mean([r[k] for r in rows])) for k in keys}
    full = measures("fixed16",1.)
    def rank(z):
        return (all(z[k]>=full[k]-.02 for k in ("transfer","retention","acquire")),z["net"])
    grid = {m:{str(s):measures(m,s) for s in SCALES} for m in KINDS}
    scales = {m:max(SCALES,key=lambda s:rank(grid[m][str(s)])) for m in KINDS}
    winner = max(KINDS,key=lambda m:rank(grid[m][str(scales[m])]))
    fixed = {m:measures(m,1.) for m in FIXED}
    best = max(FIXED,key=lambda m:rank(fixed[m]))
    save_json(ART/"selection.json",dict(candidate=winner,scales=scales,grid=grid,fixed=fixed,best_fixed=best,
              confidence=measures("confidence",1.),train=FIT_IDS,calibration=CAL_IDS,evaluation=EVAL_IDS))


def evaluate_worker(rid):
    policy = StoppingController.load()
    banks = banks_for(rid,roles("AB",CORE))
    candidate = policy.config["candidate"]
    for reg in REGIMES:
        envs = [environment(rid,o,"EVAL",reg,banks) for o in (0,1)]
        for cap in CAPACITIES:
            lengths = []
            for o,events in enumerate(envs):
                name = filename(rid,reg,o,cap)
                path = ART/"decisions"/name
                if not path.exists():
                    arms = {m:trajectory(policy,events,cap,m) for m in (*FIXED,"confidence",*KINDS)}
                    for k in (8,16):
                        arms[f"coverage{k}"] = trajectory(policy,events,cap,f"fixed{k}",query="coverage")
                    arms["adaptive_coverage"] = trajectory(policy,events,cap,candidate,query="coverage")
                    save_json(path,dict(reader=rid,regime=reg,order=o,cap=cap,stream=fingerprint(events),arms=arms))
                sealed = load_json(path)
                lengths.append([len(s["indices"]) for s in sealed["arms"][candidate]["stages"]])
            for o,events in enumerate(envs):
                path = ART/"yoked"/filename(rid,reg,o,cap)
                if path.exists():
                    load_json(path)
                    continue
                schedule = rng("yoked",rid,reg,o,cap).permutation(lengths[1-o]).tolist()
                track = trajectory(policy,events,cap,"yoked",schedule=schedule)
                save_json(path,dict(from_order=1-o,budgets=schedule,stream=fingerprint(events),track=track))
    return rid


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with worker_lock(ART/".lock"):
        ancestors = [R10/s for s in ("artifacts/protocol.json","artifacts/fit_seal.json","artifacts/selection_seal.json",
                   "artifacts/complete.json","analysis/verification_seal.json","analysis/extension_verification_seal.json")]
        for path in ancestors:
            verify(load_json(path)["files"])
        seal(ART/"protocol.json",[ROOT/s for s in SOURCES]+ancestors)
        if (ART/"complete.json").exists():
            verify(load_json(ART/"complete.json")["files"])
            print("R11 completada y verificada.",flush=True)
            return
        if not (ART/"environment.json").exists():
            save_json(ART/"environment.json",dict(device=device,gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                       python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__)))
        if device!=load_json(ART/"environment.json")["device"]:
            raise ValueError("different device on resume")
        library,selection = ancestry()
        fit_seal = ART/"fit_seal.json"
        if not fit_seal.exists():
            fit_roles = roles("A",(*CORE,"teacher"))
            for group in range(4):
                encode(group,"inherited",library,selection,fit_roles,device)
            parallel(teacher_worker,FIT_IDS)
            fit_stoppers(device)
            seal(fit_seal,[ART/"protocol.json",*tree(ART/"models"),*tree(ART/"teacher"),*files_for(fit_roles,FIT_IDS)])
        verify(load_json(fit_seal)["files"])
        choice_seal = ART/"selection_seal.json"
        if not choice_seal.exists():
            cal_roles = roles("A",(*CORE,"cal"))
            for group in (4,5):
                encode(group,"inherited",library,selection,cal_roles,device)
            parallel(calibration_worker,CAL_IDS)
            select()
            seal(choice_seal,[fit_seal,ART/"selection.json",*tree(ART/"calibration"),*files_for(cal_roles,CAL_IDS)])
        verify(load_json(choice_seal)["files"])
        decision_seal = ART/"decisions_seal.json"
        if not decision_seal.exists():
            pub = roles("AB",CORE)
            for group in range(6):
                encode(group,"fresh",library,selection,pub,device)
            parallel(evaluate_worker,EVAL_IDS)
            seal(decision_seal,[choice_seal,*tree(ART/"decisions"),*tree(ART/"yoked"),*files_for(pub,EVAL_IDS)])
        verify(load_json(decision_seal)["files"])
        private = roles("AB",("judge","advisor"))+list(TRIO_ROLES)
        for group in range(6):
            encode(group,"fresh",library,selection,private,device)
        parallel(score_worker,EVAL_IDS)
        parallel(trio_worker,EVAL_IDS)
        summarize()
        seal(ART/"complete.json",tree(ART))
        verify(load_json(ART/"complete.json")["files"])
        print("R11 completada y verificada.",flush=True)


if __name__=="__main__":
    main()
