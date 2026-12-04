"""Restartable phase execution. One hash-chained checkpoint per life and stage."""
import argparse
import subprocess
import sys
from time import perf_counter
from base63 import OUT,ROOT,PREV,PILOT,PANELS,unit
from campaign_r8 import seal
from common53 import ART,ROOT as G53,check
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from run60 import parallel

def jobs(stage):
    n=8 if stage=="pilot" else load_json(OUT/"allocation.json")["n"]
    return [(p,i) for i in range(n) for p in ((PILOT,) if stage=="pilot" else PANELS)]

def sensors(stage,private=False):
    subprocess.run([sys.executable,"-B",str(ROOT/"sensors63.py"),stage,*(["--private"] if private else [])],check=True)

def group(stage,name,func,folders,parents,workers):
    end=OUT/f"{stage}_{name}.json"
    for item in parents: check(item)
    if not end.exists():
        clock=perf_counter()
        units=jobs(stage)
        parallel(func,units,workers)
        cost=OUT/f"{stage}_{name}_cost.json"
        save_json(cost,{"wall_s":perf_counter()-clock,"workers":workers,"lives":len(units)})
        outputs=[unit(folder,p,i,s) for p,i in units for folder in folders for s in (".npz",".json")]
        seal(end,[*parents,cost,*outputs])
    check(end)
    print(stage,name,len(jobs(stage)),flush=True)
    return end

def public(stage,workers):
    from teach63 import generate
    from autonomy63 import simulate
    sensors(stage)
    design=OUT/f"{stage}_design.json"
    parents=[OUT/"sensors"/f"{stage}_public.json",PREV/"artifacts/delivery.json",ART/"risk/fit.json"]
    if stage=="confirm": parents.append(OUT/"allocation_seal.json")
    for p in parents: check(p)
    seal(design,[*parents,*(ROOT/f for f in ("PROTOCOL.md","run.sh","run63.py","ecology63.py","calendar63.py","teach63.py","autonomy63.py")),
                 PREV/"ecology62.py",ROOT.parent/"phase6_1/recover61.py",ROOT.parent/"phase6_0/lesions.py",
                 ART/"risk/risk.joblib",*(G53/f for f in ("anatomy53.py","life53.py","risk53.py","run.sh"))])
    trained=group(stage,"teaching",generate,("teaching","detached","vault"),[design],workers)
    return group(stage,"autonomy",simulate,("autonomy",),[trained],workers)

def grade_stage(stage,workers):
    from grade63 import score
    closed=public(stage,workers)
    design=OUT/f"{stage}_exam_design.json"
    seal(design,[closed,ROOT/"grade63.py",ROOT/"stats63.py",ROOT/"PROTOCOL.md",ROOT.parent/"phase6_1/grade61.py"])
    sensors(stage,True)
    return group(stage,"scores",score,("scores",),[design,OUT/"sensors"/f"{stage}_judge.json"],workers)

def verify():
    for p in (OUT/"sensors/design.json",*(OUT/"sensors"/f"{stage}_{r}.json" for stage in ("pilot","confirm") for r in ("public","judge")),
              *(OUT/f"{stage}_{r}.json" for stage in ("pilot","confirm") for r in ("design","teaching","autonomy","exam_design","scores")),
              OUT/"allocation_seal.json",OUT/"results_seal.json",OUT/"audit_seal.json",OUT/"delivery.json"):
        check(p)
    print("Integridad de diseño, lectores, alumnos desconectados, jueces, auditoría e informe verificada.",flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",nargs="?",default="all",choices=("all","public-pilot","pilot","confirm","audit","report","verify","test"))
    parser.add_argument("--workers",type=int,default=14)
    args=parser.parse_args()
    if args.action=="verify": verify();return
    if args.action=="test":
        import pytest
        sys.exit(pytest.main(["-q","-p","no:cacheprovider",str(ROOT/"test63.py")]))
    with worker_lock(OUT/".campaign.lock"):
        if args.action=="public-pilot": public("pilot",args.workers);return
        if args.action in ("all","pilot"):
            from stats63 import allocate
            grade_stage("pilot",args.workers)
            allocate()
        if args.action in ("all","confirm"):
            from stats63 import analyze
            check(OUT/"allocation_seal.json")
            grade_stage("confirm",args.workers)
            analyze()
        if args.action in ("all","confirm","audit"):
            from audit63 import audit
            audit(args.workers)
        if args.action in ("all","confirm","report"):
            from report63 import deliver
            deliver()

if __name__=="__main__":main()
