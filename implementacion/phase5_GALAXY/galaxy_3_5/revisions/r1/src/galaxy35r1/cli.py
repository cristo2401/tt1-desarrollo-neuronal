from __future__ import annotations

import argparse
import json
import shutil
import signal
import tempfile
import time
from pathlib import Path

import torch
from galaxy2_r14.cli import run_pool
from galaxy35.catalog import parent_key
from galaxy35.common import initialize, resource_guard
from galaxy35.experiment import arm_specs, data_for, make_arm
from galaxy35.training import fit
from neurodev_galaxy2.durability import load_json, save_json, worker_lock

from .catalog import prepare, queries
from .common import ART, freeze, put, settings, verify_freeze, verify_predecessor
from .experiment import arm_job, arm_jobs, feature_job, parent_job
from .runtime import BootstrapCarrier


def benchmark(catalog):
    path = ART / "hardware_benchmark.json"
    if path.exists():
        return load_json(path)
    rows, measurements = queries(catalog), []
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        resource_guard(ART, device=device)
        for layout in ("SET", "SEQUENCE", "GRID"):
            q = next(
                q
                for q in rows
                if q["layout"] == layout
                and "EPISODIC" in q["mechanism"]
                and q["policy"] == "private"
            )
            block = next(b for b in catalog["blocks"] if b["id"] == q["block"])
            q = {**q, "cohort": "R1_TECHNICAL_TIMING_ONLY"}
            parent = BootstrapCarrier(351019, q["insertion"], layout=layout)
            specs, _ = arm_specs(block)
            model, data = make_arm(parent, q, specs["PQ3"]), data_for(q)
            directory = Path(tempfile.mkdtemp(prefix="technical_", dir=ART))
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            fit(
                model,
                data["b_train"],
                data["b_qual"],
                updates=32,
                seed=351019,
                directory=directory,
                device=device,
                cfg=settings(),
            )
            if device == "cuda":
                torch.cuda.synchronize()
            measurements.append(
                {
                    "device": device,
                    "layout": layout,
                    "updates": 32,
                    "seconds": time.perf_counter() - start,
                    "cuda_peak_bytes": torch.cuda.max_memory_allocated()
                    if device == "cuda"
                    else 0,
                }
            )
    return put(path, {"measurements": measurements, "quality_used": False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "prepare",
            "benchmark",
            "collect",
            "status",
            "analyze",
            "learn",
            "diagnostics",
            "verify",
        ),
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 0 < args.max_seconds <= 7200:
        parser.error("session budget exceeded")
    initialize()
    ART.mkdir(parents=True, exist_ok=True)
    resource_guard(ART)
    if args.stage == "verify":
        print(json.dumps(verify_predecessor()))
        if (ART / "data_freeze.json").exists():
            verify_freeze()
        return 0
    if args.stage == "status":
        print(
            json.dumps(
                load_json(ART / "live_status.json")
                if (ART / "live_status.json").exists()
                else {"status": "NOT_STARTED"}
            )
        )
        return 0
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _frame: stopped.append(str(number)))
    deadline = time.perf_counter() + args.max_seconds
    with worker_lock(ART / ".pipeline.lock"):
        if args.stage == "prepare":
            catalog = prepare()
            print(
                json.dumps(
                    {
                        "blocks": len(catalog["blocks"]),
                        "programs": 5 * len(catalog["blocks"]),
                        "pools": len(queries(catalog)),
                        "rejections": catalog["rejections"],
                    }
                )
            )
            return 0
        catalog = load_json(ART / "catalog.json")
        if args.stage == "benchmark":
            print(json.dumps(benchmark(catalog)))
            return 0
        if args.stage == "collect":
            verify_predecessor()
            freeze()
            verify_freeze()
            if (ART / "completed.json").exists():
                print(json.dumps(load_json(ART / "completed.json")))
                return 0
            rows = queries(catalog)
            blocks = {b["id"]: b for b in catalog["blocks"]}
            jobs = [
                (parent_job, list({parent_key(q): q for q in rows}.values())),
                (feature_job, [(q, blocks[q["block"]]) for q in rows]),
                (arm_job, arm_jobs(rows, catalog)),
            ]
            if not (ART / "resource_budget.json").exists():
                put(
                    ART / "resource_budget.json",
                    {"initial_free_disk_gib": shutil.disk_usage(ART).free / 2**30},
                )
            cfg = settings()
            cfg["minimum_free_disk_gib"] = max(
                cfg["minimum_free_disk_gib"],
                load_json(ART / "resource_budget.json")["initial_free_disk_gib"] - 30,
            )
            start = time.perf_counter()
            for function, queue in jobs:
                result = run_pool(
                    function,
                    queue,
                    workers=args.workers,
                    output=ART,
                    stage=function.__name__,
                    config=cfg,
                    deadline=deadline,
                    stopped=stopped,
                )
                if result is None:
                    return 2
                if function is parent_job and any(
                    r["qualification"]["accuracy"] < 0.85 for r in result
                ):
                    raise RuntimeError("unqualified anchor; no selective replacement")
            put(
                ART / "completed.json",
                {
                    "status": "COMPLETE",
                    "pools": len(rows),
                    "arms": len(jobs[-1][1]),
                    "seconds": time.perf_counter() - start,
                    "reserved_cohort_opened": False,
                    "confirmatory_claims_allowed": False,
                },
            )
            save_json(
                ART / "live_status.json",
                {"status": "COMPLETE", "stage": "collect", "arms": len(jobs[-1][1])},
            )
        else:
            verify_freeze()
            if args.stage == "analyze":
                from .analysis import run
            elif args.stage == "diagnostics":
                from .diagnostics import run
            else:
                from .learning import run

            def pause(_signal, _frame):
                raise KeyboardInterrupt("session paused; resume from atomic checkpoint")

            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
                signal.signal(sig, pause)
            signal.setitimer(
                signal.ITIMER_REAL, max(0.001, deadline - time.perf_counter())
            )
            try:
                print(json.dumps(run(catalog)))
            except KeyboardInterrupt:
                print(json.dumps({"status": "PAUSED_RESUMABLE", "stage": args.stage}))
                return 2
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
