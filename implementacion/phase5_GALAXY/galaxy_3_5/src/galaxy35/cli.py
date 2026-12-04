from __future__ import annotations

import argparse
import json
import signal
import tempfile
import time
from pathlib import Path

import torch
from galaxy2_r14.cli import run_pool
from neurodev_galaxy2.durability import load_json, save_json, worker_lock

from .catalog import parent_key, prepare, queries
from .common import (
    ART,
    freeze,
    initialize,
    put,
    resource_guard,
    settings,
    verify_freeze,
)
from .experiment import (
    arm_job,
    arm_jobs,
    arm_specs,
    data_for,
    feature_job,
    make_arm,
    parent_job,
)
from .runtime import PairCarrier
from .training import fit


def benchmark(catalog):
    measurements = []
    rows = queries(catalog)
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        resource_guard(ART, device=device)
        for layout in ("SET", "SEQUENCE", "GRID"):
            row = next(
                q
                for q in rows
                if q["layout"] == layout and "EPISODIC" in q["mechanism"]
            )
            block = next(b for b in catalog["blocks"] if b["id"] == row["block"])
            q = {**row, "cohort": "technical_benchmark_only"}
            specs, _ = arm_specs(block)
            parent = PairCarrier(351019, q["insertion"], layout=layout).to(device)
            model = make_arm(parent, q, specs["PQ3"])
            data = data_for(q)
            directory = Path(tempfile.mkdtemp(prefix="technical_", dir=ART))
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            fit(
                model,
                data["b_train"],
                data["b_qual"],
                updates=32,
                seed=351019,
                directory=directory,
                device=device,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            measurements.append(
                {
                    "device": device,
                    "layout": layout,
                    "updates": 32,
                    "seconds": time.perf_counter() - started,
                    "cuda_peak_bytes": torch.cuda.max_memory_allocated()
                    if device == "cuda"
                    else 0,
                    "quality_not_used_for_device_selection": True,
                }
            )
            del model, parent, data
    return put(
        ART / "hardware_benchmark.json",
        {
            "measurements": measurements,
            "cpu_workers_to_calibrate": [1, 6, 12],
            "no_quality_decision": True,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "prepare",
            "benchmark",
            "pilot",
            "status",
            "analyze",
            "learn",
            "diagnostics",
            "report",
            "predecessors",
            "release",
            "predictor-costs",
            "depth-control",
            "audit",
        ),
    )
    parser.add_argument(
        "--cohort", choices=("pilot", "fit", "calibration", "reserved"), default="pilot"
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 0 < args.max_seconds <= 7200:
        parser.error("worker/session budget exceeded")
    if args.device == "cuda" and args.workers != 1:
        parser.error("paired CUDA runner uses one worker; batch predictor separately")
    initialize()
    output = ART / args.cohort
    output.mkdir(parents=True, exist_ok=True)
    resource_guard(output, device=args.device)
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _frame: stopped.append(str(number)))
    deadline = time.perf_counter() + args.max_seconds
    with worker_lock(output / ".pipeline.lock"):
        if args.stage == "prepare":
            catalog = prepare(args.cohort, output)
            print(
                json.dumps(
                    {
                        "blocks": len(catalog["blocks"]),
                        "programs": 5 * len(catalog["blocks"]),
                        "contexts": len(queries(catalog)),
                        "rejections": catalog["rejections"],
                    }
                )
            )
            return 0
        if args.stage == "status":
            print(
                json.dumps(
                    load_json(output / "live_status.json")
                    if (output / "live_status.json").exists()
                    else {"status": "NOT_STARTED"}
                )
            )
            return 0
        catalog = load_json(output / "catalog.json")
        if args.stage == "benchmark":
            print(json.dumps(benchmark(catalog)))
            return 0
        if args.stage == "pilot":
            if args.cohort != "pilot":
                parser.error(
                    "main reserve requires a separate post-pilot preregistration; not yet authorized by this runner"
                )
            freeze(output, catalog, args.device)
            rows = queries(catalog)
            parents = list(
                {parent_key(q): (q, str(output), args.device) for q in rows}.values()
            )
            features = [(q, str(output), args.device) for q in rows]
            arms = arm_jobs(catalog, rows, output, args.device)
            for function, jobs in (
                (parent_job, parents),
                (feature_job, features),
                (arm_job, arms),
            ):
                result = run_pool(
                    function,
                    jobs,
                    workers=args.workers,
                    output=output,
                    stage=function.__name__,
                    config=settings(),
                    deadline=deadline,
                    stopped=stopped,
                )
                if result is None:
                    return 2
                if function is parent_job and any(
                    r["qualification"]["accuracy"] < 0.85 for r in result
                ):
                    raise RuntimeError(
                        "an anchor failed qualification; no candidate replacement"
                    )
            put(
                output / "completed.json",
                {
                    "status": "PILOT_COMPLETE",
                    "contexts": len(rows),
                    "arms": len(arms),
                    "independent_blocks": len(catalog["blocks"]),
                    "confirmatory_claims_allowed": False,
                    "automatic_deployment_allowed": False,
                },
            )
            save_json(
                output / "live_status.json",
                {"status": "COMPLETE", "stage": "pilot", "arms": len(arms)},
            )
        elif args.stage == "analyze":
            verify_freeze(output)
            from .analysis import analyze

            print(json.dumps(analyze(output, catalog)))
        elif args.stage == "learn":
            verify_freeze(output)
            from .learning import run

            def pause_predictor(_signal, _frame):
                raise KeyboardInterrupt("predictor session paused")

            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
                signal.signal(sig, pause_predictor)
            signal.setitimer(
                signal.ITIMER_REAL, max(0.001, deadline - time.perf_counter())
            )
            try:
                print(json.dumps(run(output, catalog, device=args.device)))
            except KeyboardInterrupt:
                print(
                    json.dumps(
                        {
                            "status": "PAUSED",
                            "resume": "repeat the same learn command; atomic epoch checkpoints retained",
                        }
                    )
                )
                return 2
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        elif args.stage == "diagnostics":
            if args.device != "cpu":
                parser.error("diagnostic panel is frozen to CPU")
            from .diagnostics import job
            from .diagnostics import prepare as prepare_diagnostics

            jobs = prepare_diagnostics(output, catalog)
            records = run_pool(
                job,
                jobs,
                workers=args.workers,
                output=output / "diagnostics",
                stage="diagnostic_panel",
                config=settings(),
                deadline=deadline,
                stopped=stopped,
            )
            if records is None:
                return 2
            put(
                output / "diagnostics/completed.json",
                {
                    "cases": len(jobs),
                    "available": sum(r["available"] for r in records),
                    "status": "COMPLETE",
                    "confirmatory": False,
                },
            )
        elif args.stage == "audit":
            print(json.dumps(verify_freeze(output)))
        elif args.stage == "report":
            from .reporting import report

            print(json.dumps(report(output)))
        elif args.stage == "predecessors":
            from .verification import predecessors

            print(json.dumps(predecessors()))
        elif args.stage == "predictor-costs":
            from .predictor_costs import run

            print(json.dumps(run(output)))
        elif args.stage == "depth-control":
            from .depth_control import run

            print(json.dumps(run(output, catalog, device=args.device)))
        elif args.stage == "release":
            from .verification import release

            record = release()
            print(
                json.dumps({"status": record["status"], "files": len(record["files"])})
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
