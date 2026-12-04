"""Seal the public campaign before scoring. Resume on a whole-life boundary."""
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

from campaign_r8 import seal
from common53 import ART, PANELS, ROOT as G53, check
from neurodev_galaxy2.durability import worker_lock
from prepare60 import prepare_life
from streams60 import OUT, ROOT, unit_path


PILOT = [(panel, life) for life in range(4) for panel in PANELS]
EXTENSION = [(panel, life) for life in range(4, 24) for panel in PANELS]
JOBS = PILOT + EXTENSION


def campaign_files(groups, jobs):
    return [unit_path(group, *job) for job in jobs for group in groups]


def parallel(fn, jobs, workers):
    if workers == 1:
        for job in jobs:
            fn(job)
        return
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers), mp_context=mp.get_context("fork")) as pool:
        for _ in pool.map(fn, jobs, chunksize=1):
            pass


def prepare(pilot_only, workers):
    inputs = [ART / "decisions_seal.json", ART / "sensors/fit_seal.json", ART / "design.json", ART / "risk/fit.json"]
    for path in inputs:
        check(path)
    sources = ["PROTOCOL.md", "run.sh", "run60.py", "streams60.py", "lesions.py", "prepare60.py"]
    seal(OUT / "design.json", [*(ROOT / s for s in sources), *inputs, G53 / "run.sh"])
    groups = ("selection", "vault", "students")
    pilot = OUT / "pilot_seal.json"
    if not pilot.exists():
        parallel(prepare_life, PILOT, workers)
        seal(pilot, [OUT / "design.json", *campaign_files(groups, PILOT)])
    check(pilot)
    if pilot_only:
        print("Ocho vidas piloto guardadas en disco.", flush=True)
        return
    end = OUT / "public_seal.json"
    if not end.exists():
        parallel(prepare_life, EXTENSION, workers)
        seal(end, [pilot, OUT / "design.json", *campaign_files(groups, JOBS)])
    check(end)
    print("Decisiones públicas congeladas para las 48 vidas.", flush=True)


def score(workers):
    from evaluate60 import score_life
    public = OUT / "public_seal.json"
    check(public)
    # Pin evaluator and analysis code before any judge labels are loaded for the interventions.
    design = OUT / "score_design.json"
    seal(design, [public, ART / "complete.json", ART / "sensors/judges_seal.json",
                  ROOT / "evaluate60.py", ROOT / "analysis60.py", ROOT / "PROTOCOL.md"])
    check(ART / "complete.json")
    check(ART / "sensors/judges_seal.json")
    end = OUT / "score_seal.json"
    if not end.exists():
        parallel(score_life, JOBS, workers)
        seal(end, [design, *campaign_files(("scores",), JOBS)])
    check(end)
    print("Jueces y controles de 6.0 evaluados.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "prepare", "score", "analyze", "all", "verify"), nargs="?", default="all")
    p.add_argument("--workers", type=int, default=min(10, len(os.sched_getaffinity(0))))
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    with worker_lock(OUT / ".campaign.lock"):
        if args.stage in ("pilot", "prepare", "all"):
            prepare(args.stage == "pilot", args.workers)
        if args.stage in ("score", "all"):
            score(args.workers)
        if args.stage in ("analyze", "all"):
            from analysis60 import analyze
            analyze()
        if args.stage == "verify":
            for stamp in ("design", "pilot_seal", "public_seal", "score_design", "score_seal", "analysis_seal"):
                check(OUT / f"{stamp}.json")
            print("Integridad verificada para todas las etapas.", flush=True)


if __name__ == "__main__":
    main()
