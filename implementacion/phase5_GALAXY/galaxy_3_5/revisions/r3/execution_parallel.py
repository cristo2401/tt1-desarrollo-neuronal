"""Execution-only E1: isolated CPU fits and one CUDA worker; unchanged frozen fitter."""
from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import signal
import time
from pathlib import Path

from neurodev_galaxy2.durability import load_json, save_json
from neurodev_galaxy2.provenance import file_sha256
from galaxy35r3.common import ART, NAMES, SEEDS, verify, session, put

_data = None
_domain = None
_device = None


def initialize(device):
    global _data, _domain, _device
    from galaxy35r3 import training
    from galaxy35r3.data import load_base, select_domain
    training.setup(device)
    _data, pools = load_base()
    _domain, _ = select_domain(_data, pools, spatial=device == "cuda")
    _device = device


def routed_fit(arguments):
    """Each process owns its ledger; only the coordinator writes the global ledger."""
    from galaxy35r3 import training
    name, fold, seed, deadline = arguments
    key = f"{name}_fold{fold}_seed{seed}"
    private = ART / "worker_ledgers" / (key + ".json")
    public = ART / "fit_ledger.json"
    original_load, original_put = training.load_json, training.put
    def local_load(path):
        if Path(path) == public:
            return original_load(private) if private.exists() else {"prior_fits": 261, "new_fit_limit": 45, "fits": {}}
        return original_load(path)
    def local_put(path, value):
        return original_put(private if Path(path) == public else path, value)
    training.load_json, training.put = local_load, local_put
    try:
        return training.fit(name, fold, seed, _domain, _device, deadline, lambda: False)
    finally:
        training.load_json, training.put = original_load, original_put


def run(max_seconds):
    verify()
    metadata = {"execution_file": str(Path(__file__).resolve()), "sha256": file_sha256(Path(__file__)),
                "technical_test_sha256": file_sha256(Path(__file__).with_name("tests_execution.py")),
                "scientific_freeze": file_sha256(ART / "freeze.json"),
                "backend_by_config": {n: "cuda" if n.startswith("G_") else "cpu" for n in NAMES},
                "cpu_workers": 6, "gpu_workers": 1, "new_fit_limit": 45,
                "completed_fits_preserved": True, "hyperparameters_and_data_unchanged": True}
    path = ART / "execution_E1.json"
    if path.exists() and load_json(path) != metadata:
        raise ValueError("execution identity changed")
    put(path, metadata)
    stopped = False
    def stop(_sig, _frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with session(max_seconds) as deadline:
        ledger_path = ART / "fit_ledger.json"
        ledger = load_json(ledger_path)
        pending = []
        for name in NAMES:
            for fold in range(3):
                for seed in SEEDS:
                    key = f"{name}_fold{fold}_seed{seed}"
                    result_path = ART / "fits" / key / "result.json"
                    if result_path.exists():
                        result = load_json(result_path)
                        if result["status"] != "COMPLETE":
                            raise ValueError("do not replace a failed fit")
                        ledger["fits"][key] = {"status": "COMPLETE", "name": name, "fold": fold, "seed": seed, "seconds": result["seconds"]}
                    else:
                        ledger["fits"].setdefault(key, {"status": "QUEUED", "name": name, "fold": fold, "seed": seed})
                        pending.append((name, fold, seed, deadline))
        if len(ledger["fits"]) != 45:
            raise ValueError("unexpected global fit budget")
        put(ledger_path, ledger)
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(6, mp_context=context, initializer=initialize, initargs=("cpu",)) as cpu, concurrent.futures.ProcessPoolExecutor(1, mp_context=context, initializer=initialize, initargs=("cuda",)) as gpu:
            jobs = {(gpu if args[0].startswith("G_") else cpu).submit(routed_fit, args): args for args in pending}
            for future in concurrent.futures.as_completed(jobs):
                args = jobs[future]
                key = f"{args[0]}_fold{args[1]}_seed{args[2]}"
                if future.cancelled():
                    continue
                try:
                    result = future.result()
                    ledger["fits"][key].update(status=result["status"], seconds=result.get("seconds"))
                    print({k: result[k] for k in ("status", "name", "fold", "seed", "seconds", "parameters") if k in result}, flush=True)
                except Exception as error:
                    ledger["fits"][key].update(status="INFRASTRUCTURE_OR_NUMERICAL_ERROR", error=repr(error))
                    stopped = True
                    print({"failed": key, "error": repr(error)}, flush=True)
                put(ledger_path, ledger)
                if stopped or time.perf_counter() >= deadline:
                    for waiting in jobs:
                        waiting.cancel()
        verify()
        if any(v["status"] != "COMPLETE" for v in ledger["fits"].values()):
            raise RuntimeError("campaign paused or failed; inspect ledger before resuming")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seconds", type=int, default=3600)
    run(parser.parse_args().max_seconds)
