"""Run in the historical Mamba environment. Each life and each gate is resumable."""
import argparse
from pathlib import Path
import subprocess,sys
from time import perf_counter
from base64tt import OUT,ROOT,PREV,PANELS,addr
from campaign_r8 import seal
from common53 import check,R13,ART
from experiment import sha
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from run60 import parallel
from integration64 import generate as integrate
from birth64 import generate as descend
from grade64 import score
from stats64 import allocate,summarize

def design():
    from anatomy53 import __file__ as anatomy
    from life53 import __file__ as life
    from risk53 import __file__ as risk
    f=OUT/"design.json"
    deps=[PREV/"artifacts/results_seal.json",PREV/"artifacts/audit_seal.json",PREV/"artifacts/diagnostico_D/results_seal.json",
          ROOT.parent/"phase6_1/artifacts/example_seal.json",ART/"risk/fit.json",R13/"artifacts/fit_seal.json"]
    for d in deps:check(d)
    source=["PROTOCOL.md","SENSORES.md","base64tt.py","sensors64.py","ecology64.py","integration64.py",
            "replay64.py","birth64.py","grade64.py","stats64.py","run64.py","run.sh"]
    seal(f,[*(ROOT/s for s in source),*deps,Path(anatomy),Path(life),Path(risk),PREV/"teach63.py",PREV/"ecology63.py",
            PREV/"calendar63.py",ROOT.parent/"phase6_2/ecology62.py",ROOT.parent/"phase6_1/refine61.py",
            ROOT.parent/"phase6_1/artifacts/refinement/tables.npz",ROOT.parent/"phase6_1/artifacts/example/product.f32",
            ROOT.parent/"phase6_1/recover61.py",ROOT.parent/"phase6_1/grade61.py",ROOT.parent/"phase6_0/lesions.py"])

def group(stage,name,fn,jobs,workers,dependencies):
    end=OUT/f"{stage}_{name}.json"
    if end.exists():check(end);return
    for f in dependencies:check(f)
    start=perf_counter();parallel(fn,jobs,workers)
    group_name="traces" if name=="trajectories" else "scores"
    paths=[addr(group_name,p,i,s) for p,i in jobs for s in (".json",".npz")]
    cost=end.with_name(end.stem+"_cost.json")
    save_json(cost,dict(wall_s=perf_counter()-start,workers=workers,lives=len(jobs)))
    seal(end,[*dependencies,cost,*paths])
    print(stage,name,len(jobs),"vidas",flush=True)

def readers(stage,private=False):
    subprocess.run([sys.executable,"-B",str(ROOT/"sensors64.py"),stage,*(["--private"] if private else [])],check=True)

def stage_run(stage,workers):
    n=8 if stage=="pilot" else load_json(OUT/"allocation.json")["n"]
    jobs=[(p,i) for i in range(n) for p in PANELS[stage]]
    readers(stage)
    deps=[OUT/"design.json",OUT/f"sensors/{stage}_public.json"]
    if stage!="pilot":deps.append(OUT/"allocation_seal.json")
    if stage=="birth":deps.append(OUT/"integration_results_seal.json")
    group(stage,"trajectories",descend if stage=="birth" else integrate,jobs,workers,deps)
    readers(stage,True)
    group(stage,"scores",score,jobs,workers,[OUT/f"{stage}_trajectories.json",OUT/f"sensors/{stage}_judge.json"])
    if stage=="pilot":allocate()
    else:summarize(stage)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("all","pilot","confirm","birth","audit","report","verify"),nargs="?",default="all")
    parser.add_argument("--workers",type=int,default=14)
    args=parser.parse_args()
    if args.workers<1:parser.error("workers debe ser positivo")
    with worker_lock(OUT/".campaign.lock"):
        if args.stage in ("all","pilot","confirm","birth"):
            design()
            for stage in ("pilot","confirm","birth"):
                if args.stage not in ("all",stage):continue
                if stage=="birth":
                    check(OUT/"integration_results_seal.json")
                    if not load_json(OUT/"integration_results.json")["birth_gate"]:
                        print("Puerta B5 cerrada por los dos paneles.",flush=True);continue
                stage_run(stage,args.workers)
        if args.stage in ("all","audit","verify"):
            from audit64 import audit,verify
            if args.stage=="verify":verify()
            else:audit(args.workers)
        if args.stage in ("all","report"):
            from report64 import report
            report()

if __name__=="__main__":main()
