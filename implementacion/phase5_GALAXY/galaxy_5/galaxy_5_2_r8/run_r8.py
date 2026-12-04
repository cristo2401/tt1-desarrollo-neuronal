"""Entry point with canonical, string-keyed output for the two per-context score tables."""
import numpy as np
import sklearn
import torch

import campaign_r8 as c
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from streams import ART,ROOT,R7,BUDGETS,CAL_IDS,EVAL_IDS,FIT_IDS,ancestry,encode_group,load_banks,panels,task_plan
from trajectory import score_trajectory


def serializable_scores(*args):
    record=score_trajectory(*args)
    for stage in record["stages"]:
        for field in ("scores","live_only"):
            stage[field]={str(task):accuracy for task,accuracy in stage[field].items()}
    return record


def score_lineage(rid):
    roles=("outside","damage_check","repair_score")
    banks=load_banks(rid,roles)
    for order in (0,1):
        data=[panels(rid,order,"EVAL",banks[r],r,512) for r in roles]
        _,specs,origins=task_plan(rid,order,"EVAL")
        for cap in BUDGETS:
            name=f"{rid}_{order}_{cap}.json"
            path=ART/"scores"/name
            if path.exists():
                load_json(path)
                continue
            trace=load_json(ART/"external_traces"/name)
            arms={k:serializable_scores(tr,*data,specs,origins) for k,tr in trace["arms"].items()}
            save_json(path,dict(rid=rid,order=order,cap=cap,arms=arms,n=512,stream=trace["stream"]),exclusive=True)
    return rid


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    with worker_lock(ART/".lock"):
        lib,sel=ancestry()
        c.seal(ART/"protocol.json",[ROOT/s for s in c.SOURCE]+[R7/"artifacts/complete.json",R7/"analysis/verification_seal.json"])
        c.seal(ART/"serialization_seal.json",[ROOT/"run_r8.py",ROOT/"SERIALIZATION.md",ART/"protocol.json"])
        done=ART/"complete.json"
        if done.exists():
            c.verify(load_json(done)["files"])
            print("Entrega R8 verificada.")
            return
        if not (ART/"environment.json").exists():
            save_json(ART/"environment.json",dict(device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,workers=c.WORKERS))
        assert load_json(ART/"environment.json")["device"]==device
        control=ART/"controller_seal.json"
        if not control.exists():
            for g in range(6):
                encode_group("inherited",g,lib,sel,(*c.PUBLIC,"teacher" if g<4 else "calibration"),device)
            c.parallel(c.training_worker,FIT_IDS)
            c.fit()
            c.parallel(c.cal_worker,CAL_IDS)
            c.pick()
            c.seal(control,[ART/"protocol.json",ART/"selection.json",*c.tree(ART/"cal"),
                        *c.tree(ART/"learners"),*c.tree(ART/"twins"),*c.tree(ART/"sensors"/"teacher"),*c.tree(ART/"sensors"/"calibration")])
        c.verify(load_json(control)["files"])
        decisions=ART/"decisions_seal.json"
        if not decisions.exists():
            for g in range(6):
                encode_group("fresh",g,lib,sel,(*c.PUBLIC,"repair_fit"),device)
            c.parallel(c.external_worker,EVAL_IDS)
            c.seal(decisions,[control,*c.tree(ART/"external_traces"),
                *(p for r in (*c.PUBLIC,"repair_fit") for p in c.tree(ART/"sensors"/r))])
        c.verify(load_json(decisions)["files"])
        for g in range(6):
            encode_group("fresh",g,lib,sel,("outside","damage_check","repair_score"),device)
        c.parallel(score_lineage,EVAL_IDS)
        c.summarize()
        c.seal(done,c.tree(ART))
        ancestry()
        c.verify(load_json(done)["files"])
        print("Entrega R8 completa y verificada.")


if __name__=="__main__":
    run()
