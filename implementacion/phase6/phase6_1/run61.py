"""Run Phase 6.1 in the TT1 Mamba environment, with separate CUDA and CPU processes."""
import argparse
import subprocess
import sys

from base61 import ROOT, OUT
from cohort61 import build_cohorts
from common53 import check
from grade61 import grade
from neurodev_galaxy2.durability import worker_lock, load_json
from stats61 import calibration, analyze
from workflow61 import prepare


def sensors(n, private=False):
    args = [sys.executable,"-B",str(ROOT/"readers61.py"),"--n",str(n)]
    if private:
        args.append("--private")
    subprocess.run(args, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=("calibrate","prepare","score","analyze","refine","demo","all","verify","audit"))
    stage = parser.parse_args().stage
    with worker_lock(OUT/".campaign.lock"):
        if stage in ("calibrate","all"):
            prepare(True)
            grade(True)
            calibration()
        if stage in ("prepare","all"):
            n = load_json(OUT/"choice.json")["n"]
            sensors(n)
            build_cohorts(n)
            prepare(False)
        if stage in ("score","all"):
            check(OUT/"trajectories_seal.json")
            sensors(load_json(OUT/"choice.json")["n"],True)
            grade(False)
        if stage in ("analyze","all"):
            analyze()
        if stage in ("refine","all"):
            from refine61 import run
            run()
        if stage in ("demo","all"):
            from deploy61 import demo
            demo()
        if stage == "verify":
            n = load_json(OUT/"choice.json")["n"]
            for part in ("sensors/design",f"sensors/public_{n}","cohort_design",f"cohorts_{n}","encoding_design",
                         "resources_seal","cal_trajectories_seal","cal_scores_design","cal_scores_seal","choice_seal",
                         "trajectories_seal",f"sensors/judges_{n}","scores_design","scores_seal","analysis_seal",
                         *("refinement/"+f for f in ("reader_design","public_readers","cohorts","design","table_seal",
                            "cal_trajectories_seal","cal_score_seal","choice_seal","trajectories_seal","judge_readers",
                            "score_seal","summary_seal")), "example_seal","audit_seal"):
                check(OUT / f"{part}.json")
            print("Archivos verificados.",flush=True)
        if stage == "audit" or (stage=="all" and not (OUT/"audit_seal.json").exists()):
            from audit61 import audit
            audit()


if __name__ == "__main__":
    main()
