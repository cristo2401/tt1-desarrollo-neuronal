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
from galaxy35.common import initialize, resource_guard
from galaxy35.training import fit
from neurodev_galaxy2.durability import load_json, save_json, worker_lock

from .catalog import key, piece_seed, prepare, queries
from .common import (
    ART,
    check_establishment,
    freeze_data,
    initialize_worker,
    put,
    session,
    settings,
    verify_freeze,
)
from .experiment import arm_job, arm_specs, data_for, parent_job
from .runtime import EstablishedCarrier


def timing_job(payload):
    q, b, device, directory = payload
    initialize_worker(device)
    q = {**q, "data_replica": 10000 + q["data_replica"]}
    model = EstablishedCarrier(352016, q["insertion"], layout=q["layout"])
    model.install("P", b["members"][0], seed=piece_seed(q, b["members"][0]))
    model.install("Q", b["members"][1], seed=piece_seed(q, b["members"][1]))
    data = data_for(q)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    fit(
        model,
        data["b_train"],
        data["b_qual"],
        updates=256,
        seed=352016,
        directory=directory,
        device=device,
        cfg=settings(),
        horizons=[64, 256],
        outer_panels={"A": data["a_eval"], "B": data["b_eval"]},
    )
    if device == "cuda":
        torch.cuda.synchronize()
    return {
        "device": device,
        "seconds": time.perf_counter() - started,
        "updates": 256,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    }


def benchmark(catalog, deadline, stopped):
    path = ART / "hardware_benchmark.json"
    if path.exists():
        return load_json(path)
    rows = queries(catalog)
    blocks = {b["id"]: b for b in catalog["blocks"]}
    selected = [
        next(q for q in rows if q["block"] == b["id"] and "EPISODIC" in q["mechanism"])
        for b in catalog["blocks"]
        if b["fold"] == 0 and b["pool_type"] == "mixed"
    ]
    records = []
    for device, workers in [
        ("cpu", 4),
        ("cpu", 8),
        ("cpu", 12),
        ("cuda", 1),
        ("cuda", 2),
    ]:
        try:
            resource_guard(ART, device=device)
        except RuntimeError as e:
            records.append(
                {"device": device, "workers": workers, "unavailable": str(e)}
            )
            continue
        out = Path(tempfile.mkdtemp(prefix=f"timing_{device}_{workers}_", dir=ART))
        queue = [
            (q, blocks[q["block"]], device, str(out / str(i)))
            for i, q in enumerate(selected * 2)
        ]
        start = time.perf_counter()
        result = run_pool(
            timing_job,
            queue,
            workers=workers,
            output=out,
            stage="timing_only",
            config=settings(),
            deadline=deadline,
            stopped=stopped,
        )
        if result is None:
            raise RuntimeError("technical benchmark paused")
        records.append(
            {
                "device": device,
                "workers": workers,
                "wall_seconds": time.perf_counter() - start,
                "jobs": len(result),
                "measurements": result,
            }
        )
    candidates = [r for r in records if "wall_seconds" in r]
    winner = min(candidates, key=lambda r: r["wall_seconds"])
    return put(
        path,
        {
            "measurements": records,
            "selected_device": winner["device"],
            "selected_workers": winner["workers"],
            "quality_used": False,
            "includes_worker_startup": True,
        },
    )


def collect(catalog, *, pilot, args, deadline, stopped):
    phase = "pilot" if pilot else "development"
    if (
        not pilot
        and not load_json(ART / "pilot_analysis.json")["opportunity"]["passed"]
    ):
        raise RuntimeError("opportunity gate closed; no expanded data")
    freeze_data(catalog)
    verify_freeze()
    if (ART / (phase + "_completed.json")).exists():
        return load_json(ART / (phase + "_completed.json"))
    hw = load_json(ART / "hardware_benchmark.json")
    device = hw["selected_device"]
    workers = min(args.workers, hw["selected_workers"])
    resource_guard(ART, device=device)
    cfg = settings()
    budget = ART / "disk_budget.json"
    if not budget.exists():
        put(budget, {"initial_free_gib": shutil.disk_usage(ART).free / 2**30})
    cfg["minimum_free_disk_gib"] = max(30, load_json(budget)["initial_free_gib"] - 50)
    rows = queries(catalog, pilot=pilot)
    blocks = {b["id"]: b for b in catalog["blocks"]}
    parents = run_pool(
        parent_job,
        [(q, blocks[q["block"]], device) for q in rows],
        workers=workers,
        output=ART,
        stage=phase + "_establishment",
        config=cfg,
        deadline=deadline,
        stopped=stopped,
    )
    if parents is None:
        return {"status": "PAUSED_RESUMABLE"}
    gate = check_establishment(parents)
    put(ART / (phase + "_establishment_gate.json"), gate)
    if not gate["passed"]:
        status = {
            "status": "STOPPED_ESTABLISHMENT_GATE",
            "gate": gate,
            "reserved_cohort_opened": False,
        }
        save_json(ART / "live_status.json", status)
        return put(ART / (phase + "_stopped.json"), status)
    eligible = {key(r["query"], parent=True) for r in parents if r["qualified"]}
    allrows = rows + (queries(catalog, pilot=True, frozen=True) if pilot else [])
    queue = [
        (q, n, spec, device)
        for q in allrows
        if key(q, parent=True) in eligible
        for n, spec in arm_specs(blocks[q["block"]])[0].items()
    ]
    results = run_pool(
        arm_job,
        queue,
        workers=workers,
        output=ART,
        stage=phase + "_adaptation_B",
        config=cfg,
        deadline=deadline,
        stopped=stopped,
    )
    if results is None:
        return {"status": "PAUSED_RESUMABLE"}
    status = {
        "status": "COMPLETE",
        "stage": phase,
        "parents": len(parents),
        "arms": len(results),
        "failed_arms": sum(r["failure"] is not None for r in results),
        "reserved_cohort_opened": False,
    }
    save_json(ART / "live_status.json", status)
    return put(ART / (phase + "_completed.json"), status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "historical",
            "prepare",
            "benchmark",
            "pilot",
            "develop",
            "analyze",
            "status",
            "verify",
            "features",
            "learn",
        ),
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("invalid worker count")
    initialize()
    ART.mkdir(parents=True, exist_ok=True)
    if args.stage == "status":
        print(
            json.dumps(
                load_json(ART / "live_status.json")
                if (ART / "live_status.json").exists()
                else {"status": "NOT_STARTED"}
            )
        )
        return 0
    if args.stage == "verify":
        print(json.dumps({"data_dependencies": len(verify_freeze()["files"])}))
        return 0
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _: stopped.append(str(number)))
    with (
        worker_lock(ART / ".pipeline.lock"),
        session(args.stage, args.max_seconds) as deadline,
    ):
        if args.stage == "historical":
            from .analysis import historical

            value = historical()
            result = {
                "summary": value["summary"],
                "cross_init_vs_size": value["opportunity"]["cross_init_vs_size"],
            }
        elif args.stage == "prepare":
            value = prepare()
            result = {
                "blocks": len(value["blocks"]),
                "roots": 270,
                "rejections": value["rejections"],
            }
        else:
            catalog = load_json(ART / "catalog.json")
            if args.stage == "benchmark":
                result = benchmark(catalog, deadline, stopped)
            elif args.stage in ("pilot", "develop"):
                result = collect(
                    catalog,
                    pilot=args.stage == "pilot",
                    args=args,
                    deadline=deadline,
                    stopped=stopped,
                )
            elif args.stage == "analyze":
                verify_freeze()
                from .analysis import analyze

                result = analyze(
                    catalog, pilot=not (ART / "development_completed.json").exists()
                )
                result = {
                    "summary": result["summary"],
                    "opportunity": {
                        k: v for k, v in result["opportunity"].items() if k != "choices"
                    },
                }
            else:
                verify_freeze()
                if (
                    not (ART / "pilot_analysis.json").exists()
                    or not load_json(ART / "pilot_analysis.json")["opportunity"][
                        "passed"
                    ]
                ):
                    raise RuntimeError(
                        "pilot opportunity gate closed; no selector fitting"
                    )
                if not (ART / "development_completed.json").exists():
                    raise RuntimeError("complete development matrix before fitting")
                if args.stage == "features":
                    from .features import run
                else:
                    from .learning import run
                result = run(catalog, args=args, deadline=deadline, stopped=stopped)
        print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
