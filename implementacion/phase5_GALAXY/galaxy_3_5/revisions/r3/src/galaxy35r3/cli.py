from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import signal
import time
import json
from neurodev_galaxy2.durability import load_json
from .common import ART, NAMES, SEEDS, freeze, verify, session, put
from .data import load_base, select_domain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "verify", "spatial", "benchmark", "train", "analyze", "status"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-seconds", type=int, default=3600)
    args = parser.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    if args.command == "freeze":
        print(json.dumps({"frozen_files": len(freeze()["files"])}), flush=True)
        return
    if args.command == "status":
        ledger = load_json(ART / "fit_ledger.json") if (ART / "fit_ledger.json").exists() else {"fits": {}}
        print(json.dumps({"spatial_pools": len(list((ART / "spatial").glob("*.json"))), "fits": ledger,
                          "analysis": (ART / "analysis.json").exists()}), flush=True)
        return
    verify()
    if args.command == "verify":
        print("Frozen sources and inherited inputs intact", flush=True)
        return
    stopped = False
    def stop(_signal, _frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    dataset, pools = load_base()
    with session(args.max_seconds) as deadline:
        if args.command == "spatial":
            from .spatial import job
            from galaxy35r2.catalog import key
            tasks = [(p["query"], p["p_program"], [c["program"] for c in p["candidates"]]) for p in pools if p["query"]["layout"] == "GRID"]
            pending = [p for p in tasks if not (ART / "spatial" / (key(p[0]) + ".json")).exists()]
            begin = time.perf_counter()
            # Bounded batches limit work left in flight on a graceful stop.
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, args.workers), mp_context=multiprocessing.get_context("spawn")) as executor:
                completed = len(tasks) - len(pending)
                for i in range(0, len(pending), args.workers * 2):
                    if stopped or time.perf_counter() >= deadline:
                        break
                    for result in executor.map(job, pending[i:i + args.workers * 2]):
                        completed += 1
                    print(json.dumps({"spatial_complete": completed, "total": len(tasks), "seconds": time.perf_counter() - begin}), flush=True)
            if completed == len(tasks):
                select_domain(dataset, pools, spatial=True)
                put(ART / "spatial_complete.json", {"pools": completed, "new_organism_training": 0})
        elif args.command == "benchmark":
            from .training import benchmark
            print(json.dumps(benchmark(dataset, args.device)), flush=True)
        elif args.command == "train":
            from .training import setup, fit
            setup(args.device)
            path = ART / "backend.json"
            backend = {"device": args.device, "workers": 1}
            if path.exists() and load_json(path) != backend:
                raise ValueError("backend changed; preserve checkpoint identity")
            put(path, backend)
            for spatial in (False, True):
                domain, _ = select_domain(dataset, pools, spatial)
                for name in [n for n in NAMES if n.startswith("G_") == spatial]:
                    for fold in range(3):
                        for seed in SEEDS:
                            if stopped or time.perf_counter() >= deadline:
                                return
                            result = fit(name, fold, seed, domain, args.device, deadline, lambda: stopped)
                            print(json.dumps({k: result[k] for k in ("status", "name", "fold", "seed", "seconds", "parameters") if k in result}), flush=True)
                            if result["status"] != "COMPLETE":
                                return
        elif args.command == "analyze":
            from .analysis import analyze
            result = analyze()
            print(json.dumps({"status": result["status"], "candidates": result["candidates_for_new_confirmatory_plan"]}), flush=True)
    verify()


if __name__ == "__main__":
    main()
