import argparse
import signal
import time

from galaxy2_r14.cli import run_pool
from neurodev_galaxy2.durability import load_json, worker_lock

from .catalog import prepare, queries
from .common import ART, freeze, initialize, parent_key, put, settings, verify
from .experiment import context_job, control_job, control_jobs, feature_job, parent_job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "pilot", "learn", "analyze"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 0 < args.max_seconds <= 7200:
        parser.error("resource/session budget exceeded")
    initialize()
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _frame: stopped.append(str(number)))
    deadline = time.perf_counter() + args.max_seconds
    with worker_lock(ART / ".pipeline.lock"):
        if args.stage == "prepare":
            print(len(prepare()["programs"]))
            return 0
        catalog = load_json(ART / "catalog.json")
        if args.stage == "pilot":
            freeze()
            rows = queries(catalog)
            unique = {parent_key(q): q for q in rows}
            for function, jobs in (
                (parent_job, list(unique.values())),
                (feature_job, rows),
                (control_job, control_jobs(rows)),
                (context_job, rows),
            ):
                result = run_pool(
                    function,
                    jobs,
                    workers=args.workers,
                    output=ART,
                    stage=function.__name__,
                    config=settings(),
                    deadline=deadline,
                    stopped=stopped,
                )
                if result is None:
                    return 2
                if function is parent_job:
                    transfer = [r for r in result if r["identity"]["regime"] == "transfer"]
                    if sum(r["mastered"] for r in transfer) < 0.9 * len(transfer):
                        raise ValueError("transfer anchors failed; stop before candidate outcomes")
            put(
                ART / "completed.json",
                {
                    "contexts": len(rows),
                    "status": "PILOT_COMPLETE",
                    "retention_not_a_gate": True,
                    "automatic_deployment_allowed": False,
                },
            )
        else:
            verify()
            assert load_json(ART / "completed.json")["contexts"] == 3072
        if args.stage == "learn":
            from .learning import run

            result = run(catalog, deadline, stopped)
            if result is None:
                return 2
            print(result)
        if args.stage == "analyze":
            from .analysis import run

            print(run(catalog))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
