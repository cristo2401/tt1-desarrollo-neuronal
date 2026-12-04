"""Restartable pilot, allocation, confirmation and independent checks."""
import argparse
import os
import subprocess
import sys
from time import perf_counter
from base62 import OUT, ROOT, PANELS, PILOT, unit
from campaign_r8 import seal
from common53 import ART, ROOT as G53, check
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from run60 import parallel

def sensors(stage, private=False):
    subprocess.run([sys.executable,"-B",str(ROOT/"sensors62.py"),stage,*(["--private"] if private else [])],check=True)

def stage_run(stage,workers):
    from teach62 import simulate
    from grade62 import grade
    count=8 if stage=="pilot" else load_json(OUT/"choice.json")["n"]
    panels=(PILOT,) if stage=="pilot" else PANELS
    jobs=[(p,i) for i in range(count) for p in panels]
    sensors(stage)
    source=OUT/(stage+"_design.json")
    targets=[ROOT/x for x in ("PROTOCOL.md","base62.py","ecology62.py","teach62.py","grade62.py","run62.py","stats62.py","run.sh")]
    targets += [OUT/"sensors"/(stage+"_public.json"),ART/"risk/fit.json",ART/"risk/risk.joblib",
                *(G53/x for x in ("life53.py","anatomy53.py","risk53.py")),
                ROOT.parent/"phase6_0/lesions.py",ROOT.parent/"phase6_1/recover61.py",ROOT.parent/"phase6_1/grade61.py"]
    if stage=="confirm": targets += [OUT/"choice_seal.json"]
    seal(source,targets)
    def group(which,fn):
        dest=OUT/f"{stage}_{which}.json"
        folder="traces" if which=="trajectories" else "scores"
        if not dest.exists():
            timer=perf_counter()
            parallel(fn,jobs,workers)
            cost=OUT/f"{stage}_{which}_cost.json"
            save_json(cost,{"wall_s":perf_counter()-timer,"workers":workers})
            parents=[source,cost,*(unit(folder,p,i,s) for p,i in jobs for s in (".npz",".json"))]
            if which=="scores": parents.extend((OUT/f"{stage}_trajectories.json",OUT/"sensors"/f"{stage}_judge.json"))
            seal(dest,parents)
        check(dest)
        print(stage,which,len(jobs),flush=True)
    group("trajectories",simulate)
    sensors(stage,True)
    group("scores",grade)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",nargs="?",default="all",choices=["pilot","confirm","all","verify","audit","test"])
    parser.add_argument("--workers",type=int,default=min(16,os.cpu_count() or 1))
    args=parser.parse_args()
    if args.action=="test":
        import pytest
        sys.exit(pytest.main(["-q","-p","no:cacheprovider",str(ROOT/"test62.py")]))
    if args.action=="verify":
        for path in (OUT/"sensors"/"design.json",*(OUT/"sensors"/(s+"_"+r+".json") for s in ("pilot","confirm") for r in ("public","judge")),
                     *(OUT/(s+"_"+r+".json") for s in ("pilot","confirm") for r in ("design","trajectories","scores")),
                     OUT/"choice_seal.json",OUT/"results_seal.json",OUT/"audit_seal.json"):
            check(path)
        print("Integridad del piloto, confirmación, resultados y auditoría verificada.")
        return
    with worker_lock(OUT/".campaign.lock"):
        if args.action in ("all","pilot"):
            from stats62 import calibrate
            stage_run("pilot",args.workers)
            calibrate()
        if args.action in ("all","confirm"):
            from stats62 import analyze
            check(OUT/"choice_seal.json")
            stage_run("confirm",args.workers)
            analyze()
        if args.action in ("all","confirm","audit"):
            from audit62 import audit
            audit()

if __name__=="__main__": main()
