import argparse
import json
import signal
import time

from galaxy2_r14.cli import run_pool
from neurodev_galaxy2.durability import load_json, save_json, worker_lock

from .catalog import prepare, queries
from .common import ART, assert_freeze, freeze, initialize, parent_key, put, settings
from .evaluation import analyze, commit, predictions
from .features import feature_job, reused_queries
from .learning import learn
from .trials import context_job, parent_job, reference_job


def dispatch(function, jobs, cohort, args, deadline, stopped):
    output = ART / cohort
    output.mkdir(parents=True, exist_ok=True)
    return run_pool(
        function,
        jobs,
        workers=args.workers,
        output=output,
        stage=function.__name__,
        config=settings(),
        deadline=deadline,
        stopped=stopped,
    )


def cohort_run(catalog, cohort, args, deadline, stopped):
    rows = queries(catalog, cohort)
    unique = {parent_key(q): q for q in rows}
    parents = dispatch(
        parent_job, [(q, "cpu") for q in unique.values()], cohort, args, deadline, stopped
    )
    if parents is None:
        return False
    quality = {
        "parents": len(parents),
        "mastered": sum(p["mastered"] for p in parents),
        "informative_lesions": sum(p["damage_informative"] for p in parents),
    }
    put(ART / cohort / "qualification.json", quality)
    if cohort == "development" and quality["mastered"] < 0.9 * len(parents):
        raise ValueError("development anchors failed; reserved test blocked")
    if dispatch(feature_job, [(q, False) for q in rows], cohort, args, deadline, stopped) is None:
        return False
    if cohort == "reserved":
        predictions(catalog)
    if (
        dispatch(
            reference_job, [(q, "cpu") for q in unique.values()], cohort, args, deadline, stopped
        )
        is None
    ):
        return False
    result = dispatch(context_job, [(q, "cpu") for q in rows], cohort, args, deadline, stopped)
    if result is None:
        return False
    put(
        ART / cohort / "completed.json",
        {
            "contexts": len(result),
            "qualification": quality,
            "numerical_rejections": sum(bool(r["failures"]) for r in result),
        },
    )
    save_json(ART / cohort / "live_status.json", {"status": "COMPLETE", "contexts": len(result)})
    return True


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "learn", "reserved", "review"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 0 < args.max_seconds <= 7200:
        parser.error("resource/session budget exceeded")
    initialize()
    ART.mkdir(parents=True, exist_ok=True)
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _frame: stopped.append(f"SIGNAL_{number}"))
    deadline = time.perf_counter() + args.max_seconds
    with worker_lock(ART / ".pipeline.lock"):
        catalog = prepare() if args.stage == "prepare" else load_json(ART / "catalog.json")
        if args.stage == "prepare":
            print({k: len(v) for k, v in catalog["selected"].items()})
            return 0
        if args.stage == "development":
            freeze("implementation")
            if (
                dispatch(
                    feature_job,
                    [(q, True) for q in reused_queries()],
                    "reused",
                    args,
                    deadline,
                    stopped,
                )
                is None
            ):
                return 2
            for cohort in ("development", "calibration"):
                if not cohort_run(catalog, cohort, args, deadline, stopped):
                    return 2
        else:
            assert_freeze("implementation")
        if args.stage == "learn":
            assert load_json(ART / "development/completed.json")["contexts"] == 1152
            assert load_json(ART / "calibration/completed.json")["contexts"] == 384
            result = learn(catalog, deadline, stopped)
            if result is None:
                return 2
            print(json.dumps(result, indent=2))
        if args.stage == "reserved":
            freeze(
                "reserved",
                list((ART / "learning").glob("*.json"))
                + list((ART / "learning").glob("*/model.json")),
            )
            if not cohort_run(catalog, "reserved", args, deadline, stopped):
                return 2
            commit()
            print(json.dumps(analyze(), indent=2))
        if args.stage == "review":
            assert_freeze("reserved")
            print(json.dumps(analyze(), indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
