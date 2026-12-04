"""Run bounded, resumable stages; scientific decisions never follow live efficacy."""

from __future__ import annotations

import argparse
import json
import signal
import time

import torch
from galaxy2_r14.cli import run_pool
from galaxy2_r14.core import CarrierModel
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import TwinBranch

from .catalog import prepare, queries
from .common import ART, assert_freeze, freeze, initialize, parent_key, put, settings
from .features import feature_job, historical_queries
from .learning import learn
from .selection import (
    analyze_ambiguity,
    analyze_noise,
    analyze_reserved,
    commit_choices,
    predict_reserved,
)
from .trials import context_job, parent_job, reference_job


def benchmark():
    path = ART / "hardware.json"
    if path.exists():
        return load_json(path)
    initialize()
    times = {}
    for name in ("cpu", "cuda"):
        if name == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(name)
        with torch.random.fork_rng(devices=[0] if name == "cuda" else []):
            torch.manual_seed(710)
            model = CarrierModel(17, 32, "POST_BODY", static_parameters=2304).to(device)
            model.branch = TwinBranch.CANDIDATE
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, foreach=False)
            x = torch.randn(32, 8, 48, device=device)
            y = (x.mean((1, 2)) > 0).long()
            for step in range(220):
                if step == 20:
                    if name == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(model(x)[0], y).backward()
                optimizer.step()
            if name == "cuda":
                torch.cuda.synchronize()
            times[name] = time.perf_counter() - start
    # This single-worker measurement does not claim CPU/GPU global optimality.
    return put(
        path,
        {
            "seconds_for_200_updates": times,
            "selected_device": min(times, key=times.get),
            "maximum_cpu_workers": 12,
            "accuracy_used_for_selection": False,
            "cuda_available": torch.cuda.is_available(),
            "scope": "SMALL_CARRIER_TECHNICAL_BENCHMARK",
        },
    )


def dispatch(function, jobs, name, args, deadline, stopped):
    output = ART / name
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
    device = args.device
    unique = {parent_key(q): q for q in rows}
    parents = dispatch(
        parent_job, [(q, device) for q in unique.values()], cohort, args, deadline, stopped
    )
    if parents is None:
        return False
    qualification = {
        "parents": len(parents),
        "mastered": sum(p["mastered"] for p in parents),
        "informative_lesions": sum(p["damage_informative"] for p in parents),
    }
    put(ART / cohort / "qualification.json", qualification)
    if cohort == "development" and qualification["mastered"] < 0.9 * len(parents):
        raise RuntimeError("development anchors failed; do not open reserved evaluation")
    if (
        cohort in ("development", "reserved")
        and dispatch(feature_job, [(q, False) for q in rows], cohort, args, deadline, stopped)
        is None
    ):
        return False
    if cohort == "reserved":
        predict_reserved(catalog)
        put(
            ART / cohort / "prediction_seal.json",
            {
                "predictions_sha256": file_sha256(ART / cohort / "predictions.json"),
                "created_before_reserved_adaptation": True,
            },
        )
    if (
        dispatch(
            reference_job, [(q, device) for q in unique.values()], cohort, args, deadline, stopped
        )
        is None
    ):
        return False
    results = dispatch(context_job, [(q, device) for q in rows], cohort, args, deadline, stopped)
    if results is None:
        return False
    put(
        ART / cohort / "completed.json",
        {
            "contexts": len(results),
            "numerical_rejections": sum(bool(r["failures"]) for r in results),
            "qualification": qualification,
        },
    )
    save_json(ART / cohort / "live_status.json", {"status": "COMPLETE", "contexts": len(results)})
    return True


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "benchmark", "development", "learn", "reserved", "ambiguity", "review"),
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 0 < args.max_seconds <= 7200:
        parser.error("outside resource/session limits")
    if args.device == "cuda" and args.workers > 1:
        parser.error("GPU concurrency needs a separate calibrated memory envelope")
    initialize()
    ART.mkdir(parents=True, exist_ok=True)
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _frame: stopped.append(f"SIGNAL_{number}"))
    deadline = time.perf_counter() + args.max_seconds
    with worker_lock(ART / ".pipeline.lock"):
        if args.stage == "prepare":
            c = prepare()
            print(
                {
                    "development": len(c["selected"]["development"]),
                    "reserved": len(c["selected"]["reserved"]),
                }
            )
            return 0
        if args.stage == "benchmark":
            print(json.dumps(benchmark(), indent=2))
            return 0
        catalog = load_json(ART / "catalog.json")
        if args.stage == "development":
            freeze("implementation", [ART / "catalog.json", ART / "hardware.json"])
            if (
                dispatch(
                    feature_job,
                    [(q, True) for q in historical_queries(catalog)],
                    "historical",
                    args,
                    deadline,
                    stopped,
                )
                is None
            ):
                return 2
            if not cohort_run(catalog, "development", args, deadline, stopped):
                return 2
            if not cohort_run(catalog, "noise", args, deadline, stopped):
                return 2
            analyze_noise(catalog)
        else:
            assert_freeze("implementation")
        if args.stage == "learn":
            assert load_json(ART / "development/completed.json")["contexts"] == 288
            print(json.dumps(learn(catalog), indent=2))
        if args.stage == "reserved":
            extras = [
                ART / "catalog.json",
                ART / "learning/summary.json",
                ART / "learning/partitions.json",
                ART / "learning/feature_contract.json",
                ART / "learning/learned/model.json",
                ART / "learning/baseline/model.json",
            ]
            freeze("reserved", extras)
            if not cohort_run(catalog, "reserved", args, deadline, stopped):
                return 2
            commit_choices()
            print(json.dumps(analyze_reserved(), indent=2))
        if args.stage == "ambiguity":
            assert_freeze("reserved")
            if not cohort_run(catalog, "ambiguity", args, deadline, stopped):
                return 2
            print(json.dumps(analyze_ambiguity(catalog), indent=2))
        if args.stage == "review":
            assert_freeze("reserved")
            print(json.dumps(analyze_reserved(), indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
