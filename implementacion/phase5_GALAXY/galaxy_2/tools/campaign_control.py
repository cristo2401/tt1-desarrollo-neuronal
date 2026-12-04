"""Operational monitor for the frozen R1.3 runner; never selects by efficacy.

Kept outside the scientific package so monitoring does not change a frozen
experiment. Its own source hash is recorded on every invocation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.revision13 import jobs, read_config, validate_run


def resources(output):
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemAvailable", "MemTotal", "SwapFree", "SwapTotal"}:
            memory[key] = int(value.split()[0]) / 2**20
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    gpu_values = None
    if gpu.returncode == 0:
        used, free, utilization = map(float, gpu.stdout.splitlines()[0].split(","))
        gpu_values = {"used_mib": used, "free_mib": free, "utilization_percent": utilization}
    return {
        "ram_gib": memory,
        "gpu": gpu_values,
        "disk_free_gib": shutil.disk_usage(output).free / 2**30,
    }


def progress(output):
    # Presence is only an operational hint. Scientific completion is checked
    # by validate_run in the runner and once more at finalization here.
    result = []
    for directory in sorted((output / "runs").glob("*")):
        head = directory / "atlas/head.json"
        count = json.loads(head.read_text())["next_sequence"] if head.exists() else 0
        result.append(
            {
                "job": directory.name,
                "atlas_events": count,
                "result_present_not_yet_validated": (directory / "run.json").exists(),
            }
        )
    return result


def final_status(output, protocol, child_exit, interruption):
    runs = [validate_run(p, protocol=protocol) for p in (output / "runs").glob("*/run.json")]
    expected = len(jobs(protocol))
    summary_path = output / "status.json"
    failed = []
    if summary_path.exists():
        failed = [
            v
            for v in load_json(summary_path).get("invocation_outcomes", [])
            if v["status"] == "FAILED"
        ]
    if failed or child_exit != 0 and interruption is None:
        status, code = "FAILED_REQUIRES_INSPECTION", 1
    elif len(runs) == expected:
        status, code = "COMPLETE_VALIDATED_NOT_SCIENTIFIC_GATE", 0
    else:
        status, code = "PAUSED_RESUMABLE_NOT_COMPLETE", 2
    return {
        "status": status,
        "completed": len(runs),
        "expected": expected,
        "failed_jobs": failed,
        "child_exit_code": child_exit,
        "interruption": interruption,
        "galaxy2_advance_allowed": False,
    }, code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    protocol = read_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    with worker_lock(args.output / ".monitor.lock"):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        operation = args.output / "operations" / stamp
        operation.mkdir(parents=True)
        identity = {
            "monitor_sha256": file_sha256(Path(__file__).resolve()),
            "config_sha256": canonical_sha256(protocol),
            "snapshot_sha256": file_sha256(args.snapshot),
            "device": args.device,
            "workers": args.workers,
            "max_seconds": args.max_seconds,
            "limit": args.limit,
            "started_utc": stamp,
            "environment_prefix": sys.prefix,
        }
        save_json(operation / "identity.json", identity, exclusive=True)
        command = [
            sys.executable,
            "-m",
            "neurodev_galaxy2.revision13",
            "campaign",
            "--config",
            str(args.config.resolve()),
            "--snapshot",
            str(args.snapshot.resolve()),
            "--output",
            str(args.output.resolve()),
            "--workers",
            str(args.workers),
            "--device",
            args.device,
        ]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        environment = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "" if args.device == "cpu" else "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
        interrupted = []

        def receive_signal(number, _frame):
            interrupted.append(f"SIGNAL_{number}")

        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, receive_signal)
        started = time.perf_counter()
        with (operation / "campaign.log").open("a") as log:
            child = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            samples = []
            try:
                while child.poll() is None:
                    elapsed = time.perf_counter() - started
                    sample = {"elapsed_seconds": elapsed, **resources(args.output)}
                    samples.append(sample)
                    live = {
                        **identity,
                        "elapsed_seconds": elapsed,
                        "resources": sample,
                        "progress": progress(args.output),
                        "status": "RUNNING",
                    }
                    save_json(args.output / "live_status.json", live)
                    if elapsed >= args.max_seconds:
                        interrupted.append("SESSION_TIME_BUDGET")
                    if sample["disk_free_gib"] < 30:
                        interrupted.append("DISK_RESERVE")
                    if sample["ram_gib"]["MemAvailable"] < 8:
                        interrupted.append("RAM_EMERGENCY_RESERVE")
                    if interrupted:
                        # Parent death terminates isolated bwrap workers; their
                        # atomic checkpoints remain resumable. No broad pkill.
                        child.terminate()
                        try:
                            child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=10)
                        break
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=20)
        seconds = time.perf_counter() - started
        result, code = final_status(
            args.output, protocol, child.returncode, interrupted[-1] if interrupted else None
        )
        result.update(
            {
                **identity,
                "elapsed_seconds": seconds,
                "resource_samples": samples,
                "includes_startup_and_validation": True,
            }
        )
        save_json(operation / "result.json", result, exclusive=True)
        save_json(args.output / "live_status.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "resource_samples"}), flush=True)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
