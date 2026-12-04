"""Resumable campaign. Public decisions for both cohorts precede all external judging."""
import hashlib
import platform

import numpy as np
import torch

from active_r10 import METHODS
from arena_r10 import ART, REGIMES, ROOT, R9, encode, load_banks, panel, series, spec, visits
from campaign_r8 import parallel, seal, tree
from experiment import verify
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from organism_r10 import ActiveDevelopmentController, score, trajectory
from pairs_r10 import PAIR_ROLES, pair_worker
from stats_r10 import summarize
from streams import CAL_IDS, EVAL_IDS, FIT_IDS, ancestry, stream_hash
from teach_r10 import TRAIN_ROLES, fit_models, make_teacher

ALPHAS = (.15,.55,1.)
SOURCES = ("PROTOCOL.md","run.sh","arena_r10.py","active_r10.py","teach_r10.py","organism_r10.py",
           "run_r10.py","pairs_r10.py","stats_r10.py","test_r10.py")


def public_roles(series_names):
    return tuple(f"{cohort}_{role}" for cohort in series_names for role in ("pool","current","extra"))


def fingerprint(env):
    h = hashlib.sha256(stream_hash([v.stream for v in env]).encode())
    for v in env:
        for val in (v.pool_x,v.pool_y):
            h.update(np.ascontiguousarray(val).tobytes())
    return h.hexdigest()


def calibration_worker(rid):
    path = ART/"calibration"/(rid+".json")
    if path.is_file():
        load_json(path)
        return rid
    banks = load_banks(rid,(*public_roles("A"),"A_cal"))
    policy = ActiveDevelopmentController.load(calibrated=False)
    rows = []
    for order in (0,1):
        env = visits(rid,order,"CAL","primary",banks)
        judge = panel(rid,order,"CAL","primary",banks["A_cal"],"cal")
        origins = spec(rid,order,"CAL","primary")[2]
        for cap in (1,2):
            for method in ("prototype","learned"):
                for alpha in (ALPHAS if method=="learned" else (.55,)):
                    track = trajectory(policy,env,cap,method,alpha)
                    z = score(track,judge,origins)["metrics"]
                    rows.append(dict(order=order,cap=cap,method=method,alpha=alpha,
                                     utility=.5*z["transfer"]+.4*z["retention"]+.1*z["acquire"],metrics=z))
    save_json(path,dict(rows=rows))
    return rid


def selection():
    rows = [x for rid in CAL_IDS for x in load_json(ART/"calibration"/(rid+".json"))["rows"]]
    def value(method,alpha):
        return float(np.mean([r["utility"] for r in rows if (r["method"],r["alpha"])==(method,alpha)]))
    alpha = max(ALPHAS,key=lambda a:value("learned",a))
    proto,learned = value("prototype",.55),value("learned",alpha)
    choice = "learned" if learned>proto else "prototype"
    save_json(ART/"selection.json",dict(candidate=choice,exploration=alpha,score=dict(prototype=proto,learned=learned),
                  grid={str(a):value("learned",a) for a in ALPHAS},fit=FIT_IDS,calibration=CAL_IDS,evaluation=EVAL_IDS))


def decisions_worker(rid):
    banks = load_banks(rid,public_roles("AB"))
    policy = ActiveDevelopmentController.load()
    alt = tuple(m for m in METHODS if m!="uniform")
    for reg in REGIMES:
        for order in (0,1):
            env = visits(rid,order,"EVAL",reg,banks)
            for cap in (1,2):
                path = ART/"decisions"/f"{rid}_{reg}_{order}_{cap}.json"
                if path.is_file():
                    load_json(path)
                    continue
                arms = {m:trajectory(policy,env,cap,m,policy.exploration,alt if m=="uniform" else ())
                        for m in METHODS}
                save_json(path,dict(reader=rid,regime=reg,order=order,capacity=cap,stream=fingerprint(env),arms=arms))
    return rid


def scoring_worker(rid):
    banks = load_banks(rid,(c+"_"+role for c in "AB" for role in ("outside","advisor")))
    for reg in REGIMES:
        cohort = series(reg)
        for order in (0,1):
            _,_,origins = spec(rid,order,"EVAL",reg)
            judge = panel(rid,order,"EVAL",reg,banks[cohort+"_outside"],"outside")
            advisor = panel(rid,order,"EVAL",reg,banks[cohort+"_advisor"],"advisor",256)
            for cap in (1,2):
                name = f"{rid}_{reg}_{order}_{cap}.json"
                path = ART/"scores"/name
                if path.is_file():
                    load_json(path)
                    continue
                record = load_json(ART/"decisions"/name)
                save_json(path,dict(stream=record["stream"],arms={m:score(track,judge,origins,advisor)
                                                   for m,track in record["arms"].items()}))
    return rid


def sensor_files(roles,ids):
    return [p for role in roles for rid in ids for p in (ART/"sensors"/role).glob(rid+".*")]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with worker_lock(ART/".lock"):
        ancestors = [R9/s for s in ("artifacts/protocol.json","artifacts/fit_seal.json","artifacts/controller_seal.json",
                                     "artifacts/complete.json","analysis/verification_seal.json")]
        for path in ancestors:
            verify(load_json(path)["files"])
        seal(ART/"protocol.json",[ROOT/s for s in SOURCES]+ancestors)
        if (ART/"complete.json").is_file():
            verify(load_json(ART/"complete.json")["files"])
            print("R10 completada y verificada.",flush=True)
            return
        library,choices = ancestry()
        if not (ART/"environment.json").exists():
            save_json(ART/"environment.json",dict(device=device,gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                           torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version()))
        if load_json(ART/"environment.json")["device"]!=device:
            raise ValueError("reanudación con otro dispositivo")
        fit_seal = ART/"fit_seal.json"
        if not fit_seal.exists():
            for group in range(4):
                encode(group,"inherited",library,choices,TRAIN_ROLES,device)
            parallel(make_teacher,FIT_IDS)
            fit_models(device)
            seal(fit_seal,[ART/"protocol.json",*tree(ART/"teacher"),*tree(ART/"models"),*sensor_files(TRAIN_ROLES,FIT_IDS)])
        verify(load_json(fit_seal)["files"])
        choice_seal = ART/"selection_seal.json"
        if not choice_seal.exists():
            for group in (4,5):
                encode(group,"inherited",library,choices,(*public_roles("A"),"A_cal"),device)
            parallel(calibration_worker,CAL_IDS)
            selection()
            seal(choice_seal,[fit_seal,ART/"selection.json",*tree(ART/"calibration"),
                              *sensor_files((*public_roles("A"),"A_cal"),CAL_IDS)])
        verify(load_json(choice_seal)["files"])
        decisions_seal = ART/"decisions_seal.json"
        if not decisions_seal.exists():
            for group in range(6):
                encode(group,"fresh",library,choices,public_roles("AB"),device)
            parallel(decisions_worker,EVAL_IDS)
            seal(decisions_seal,[choice_seal,*tree(ART/"decisions"),*sensor_files(public_roles("AB"),EVAL_IDS)])
        verify(load_json(decisions_seal)["files"])
        roles = tuple(c+"_"+r for c in "AB" for r in ("outside","advisor"))+PAIR_ROLES
        for group in range(6):
            encode(group,"fresh",library,choices,roles,device)
        parallel(scoring_worker,EVAL_IDS)
        parallel(pair_worker,EVAL_IDS)
        summarize()
        seal(ART/"complete.json",tree(ART))
        verify(load_json(ART/"complete.json")["files"])
        print("R10 completada y verificada.",flush=True)


if __name__=="__main__":
    main()
