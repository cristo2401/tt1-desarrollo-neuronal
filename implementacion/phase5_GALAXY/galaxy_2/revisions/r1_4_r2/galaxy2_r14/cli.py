"""Bounded, resumable R1.4 pipeline; no automatic scientific phase advance."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import signal
import sys
import tarfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import torch

from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE

from .analysis import analyze
from .study import (
    calibration_job,
    context_job,
    parent_job,
    prepare,
    reference_job,
    resolve_calibration,
    root,
)


def settings():
    return json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())


def freeze(output, *, calibration=None, catalog=False):
    project = root()
    revision = Path(__file__).resolve().parents[1]
    files = list((revision / "galaxy2_r14").glob("*.py"))
    files += list((revision / "tests").glob("*.py"))
    files += [
        revision / "config.json",
        revision / "PROTOCOL.md",
        revision / "CALIBRATION_AMENDMENT.md",
    ]
    legacy = project / settings()["source_campaign"]
    for name in ("source_freeze.json", "analysis_freeze.json"):
        manifest = load_json(legacy / name)
        files += [legacy / name]
        for relative, digest in manifest["files"].items():
            if file_sha256(project / relative) != digest:
                raise ValueError("frozen predecessor changed")
            files.append(project / relative)
    files += [
        project / "vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl",
        project / "configs/dependency_lock.json",
    ]
    if calibration is not None:
        files += [calibration / "calibration.json", calibration / "freeze.json"]
    if catalog:
        files.append(output / "catalog.json")
    payload = {
        "schema": "galaxy2-r14-freeze-v1",
        "settings_sha256": canonical_sha256(settings()),
        "files": {
            str(p.resolve().relative_to(project)): file_sha256(p) for p in sorted(set(files))
        },
        "python": sys.version,
        "torch": str(torch.__version__),
        "environment": sys.prefix,
        "core_wheel_active": CORE_WHEEL_ACTIVE,
        "main_outcomes_observed": False,
        "calibration": None if calibration is None else str(calibration.resolve()),
    }
    if not CORE_WHEEL_ACTIVE:
        raise ValueError("core-only R2 wheel required")
    if (output / "freeze.json").exists():
        if load_json(output / "freeze.json") != payload:
            raise ValueError("source or settings changed after freeze; create a distinct revision")
    else:
        save_json(output / "freeze.json", payload, exclusive=True)
        with tarfile.open(output / "frozen_source.tar.gz", "x:gz") as archive:
            for relative in payload["files"]:
                archive.add(project / relative, arcname=relative, recursive=False)
    return payload


def resource_pause(config, output):
    available = next(
        int(line.split()[1]) / 2**20
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if available < config["minimum_available_ram_gib"]:
        return "RAM_RESERVE"
    if shutil.disk_usage(output).free / 2**30 < config["minimum_free_disk_gib"]:
        return "DISK_RESERVE"
    return None


def run_pool(function, queue, *, workers, output, stage, config, deadline, stopped):
    results, futures, sent = [], {}, 0
    reason = None
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        while futures or sent < len(queue):
            reason = (stopped[-1] if stopped else None) or reason
            if time.perf_counter() >= deadline:
                reason = reason or "SESSION_BUDGET"
            reason = reason or resource_pause(config, output)
            while not reason and sent < len(queue) and len(futures) < workers:
                future = pool.submit(function, queue[sent])
                futures[future] = sent
                sent += 1
            if not futures:
                break
            done, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                index = futures.pop(future)
                try:
                    results.append(future.result())
                except Exception as error:  # noqa: BLE001 - coordinator records and halts on ANY worker failure
                    reason = "FAILED_REQUIRES_INSPECTION"
                    save_json(
                        output / "failure.json",
                        {
                            "stage": stage,
                            "job_index": index,
                            "error": repr(error),
                            "do_not_replace_job": True,
                        },
                    )
            live = {
                "status": "RUNNING" if reason is None else "DRAINING",
                "stage": stage,
                "completed_this_invocation": len(results),
                "expected": len(queue),
                "dispatched": sent,
                "active": len(futures),
                "pause_reason": reason,
                "galaxy2_advance_allowed": False,
            }
            save_json(output / "live_status.json", live)
            if done:
                print(json.dumps(live), flush=True)
    if reason:
        save_json(
            output / "live_status.json",
            {
                "status": "PAUSED_RESUMABLE" if reason != "FAILED_REQUIRES_INSPECTION" else reason,
                "stage": stage,
                "reason": reason,
                "completed_this_invocation": len(results),
                "expected": len(queue),
                "galaxy2_advance_allowed": False,
            },
        )
        return None
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "calibrate", "run", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    config = settings()
    if not 1 <= args.workers <= config["max_workers"]:
        parser.error("worker count outside fixed resource envelope")
    if not 0 < args.max_seconds <= config["maximum_session_seconds"]:
        parser.error("session duration outside fixed operational cap")
    output = args.output.resolve()
    original = (root() / config["source_campaign"]).resolve()
    if output == original or output.is_relative_to(original):
        parser.error("cannot write into the predecessor campaign")
    output.mkdir(parents=True, exist_ok=True)
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _frame: stopped.append(f"SIGNAL_{number}"))
    deadline = time.perf_counter() + args.max_seconds
    with worker_lock(output / ".pipeline.lock"):
        if args.command == "prepare":
            print(json.dumps({"programs": prepare(config, output)}), flush=True)
            return 0
        if args.command == "calibrate":
            freeze(output)
            if (output / "calibration.json").exists():
                resolved = load_json(output / "calibration.json")
                print(json.dumps(resolved), flush=True)
                return 0 if resolved["status"] == "CALIBRATED" else 3
            queue = []
            for layout in ("SET", "SEQUENCE", "GRID"):
                for replica in range(config["calibration_replicates"]):
                    for width, insertion in config["receivers"]:
                        for updates in config["pretrain_grid"]:
                            target = (
                                output
                                / "jobs"
                                / f"{layout}_{replica}_{width}_{insertion}_{updates}"
                            )
                            queue.append(
                                (
                                    config,
                                    layout,
                                    replica,
                                    width,
                                    insertion,
                                    updates,
                                    str(target),
                                    args.device,
                                )
                            )
            results = run_pool(
                calibration_job,
                queue,
                workers=args.workers,
                output=output,
                stage="CALIBRATION",
                config=config,
                deadline=deadline,
                stopped=stopped,
            )
            if results is None:
                return 2
            resolved = resolve_calibration(config, results)
            save_json(output / "calibration.json", resolved, exclusive=True)
            save_json(
                output / "live_status.json",
                {
                    "status": resolved["status"],
                    "completed": len(results),
                    "expected": len(queue),
                    "galaxy2_advance_allowed": False,
                },
            )
            print(json.dumps(resolved), flush=True)
            return 0 if resolved["status"] == "CALIBRATED" else 3
        if args.calibration is None:
            parser.error("run/analyze require a frozen calibration")
        calibration = args.calibration.resolve()
        freeze(calibration)  # ensure development evidence and implementation still match
        resolved = load_json(calibration / "calibration.json")
        if resolved["status"] != "CALIBRATED":
            raise ValueError("development calibration did not qualify")
        freeze(output, calibration=calibration, catalog=True)
        catalog = load_json(output / "catalog.json")
        if catalog["settings_sha256"] != canonical_sha256(config):
            raise ValueError("sampling contract changed")
        # Verify old run files without rewriting or reusing their training checkpoints.
        for relative, expected in catalog["source_run_files"].items():
            if file_sha256(root() / relative) != expected:
                raise ValueError("predecessor evidence changed")
        if args.command == "run":
            parent_queue, seen, contexts = [], set(), []
            for row in catalog["programs"]:
                for width, insertion in config["receivers"]:
                    item = (config, resolved, row, width, insertion, str(output), args.device)
                    key = (row["mechanism"], row["source_seed"], width, insertion)
                    if key not in seen:
                        seen.add(key)
                        parent_queue.append(item)
                    contexts.append(item)
            assert len(parent_queue) == 144 and len(contexts) == 864
            for stage, function, queue in (
                ("PARENTS", parent_job, parent_queue),
                ("NOOP_REFERENCES", reference_job, parent_queue),
                ("CONTEXTS", context_job, contexts),
            ):
                result = run_pool(
                    function,
                    queue,
                    workers=args.workers,
                    output=output,
                    stage=stage,
                    config=config,
                    deadline=deadline,
                    stopped=stopped,
                )
                if result is None:
                    return 2
        if (output / "analysis.json").exists() and (output / "context_atlas.json").exists():
            result = load_json(output / "analysis.json")
        else:
            result = analyze(output, config)
        save_json(
            output / "live_status.json",
            {
                "status": result["status"],
                "context_pairs": result["context_pairs"],
                "galaxy2_advance_allowed": False,
            },
        )
        print(json.dumps(result), flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
