"""Resume the frozen discovery matrix and its prespecified post-freeze diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256, package_source_sha256
from neurodev_galaxy2.revision13 import read_config


def validate_tools(project, path, protocol):
    manifest = load_json(path)
    if manifest["config_sha256"] != canonical_sha256(protocol):
        raise ValueError("analysis freeze belongs to another protocol")
    if manifest["source_sha256"] != package_source_sha256():
        raise ValueError("scientific source changed")
    for relative, expected in manifest["files"].items():
        target = Path(relative)
        if target.is_absolute() or ".." in target.parts:
            raise ValueError("unsafe frozen analysis path")
        if file_sha256(project / target) != expected:
            raise ValueError(f"frozen analysis file changed: {relative}")
    return manifest


def run_stage(command, log_path, seconds, interrupted):
    if seconds <= 0 or interrupted:
        return 2
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("a") as log:
        child = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while child.poll() is None:
                if interrupted or time.perf_counter() - started >= seconds:
                    # This group belongs exclusively to this stage. bwrap
                    # descendants also have --die-with-parent; context pool
                    # workers inherit the stage process group.
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=10)
                    return 2
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=20)
    return child.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--analysis-freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if args.max_seconds <= 30:
        parser.error("session requires more than 30 seconds")
    project = Path(__file__).resolve().parents[1]
    protocol = read_config(args.config)
    manifest = validate_tools(project, args.analysis_freeze, protocol)
    base = [sys.executable]
    post = protocol["postfreeze"]
    stages = [
        (
            "search",
            base
            + [
                str(project / "tools/campaign_control.py"),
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
                "--max-seconds",
                str(args.max_seconds - 20),
            ],
            None,
        ),
        (
            "stationary_analysis",
            base
            + [
                str(project / "tools/analyze_discovery.py"),
                "--campaign",
                str(args.output),
                "--config",
                str(args.config),
                "--output",
                str(args.output / "stationary_analysis.json"),
            ],
            args.output / "stationary_analysis.json",
        ),
        (
            "state_ablation",
            base
            + [
                str(project / "tools/state_ablation.py"),
                "--campaign",
                str(args.output),
                "--output",
                str(args.output / "postfreeze/state"),
                "--namespace",
                post["state_panel_namespace"],
            ],
            args.output / "postfreeze/state/summary.json",
        ),
        (
            "contexts",
            base
            + [
                str(project / "tools/postfreeze_contexts.py"),
                "--campaign",
                str(args.output),
                "--config",
                str(args.config),
                "--output",
                str(args.output / "postfreeze/contexts"),
                "--workers",
                str(args.workers),
            ],
            args.output / "postfreeze/contexts/summary.json",
        ),
    ]
    if "numerical_recovery" in protocol:
        origin = load_json(args.output / "recovery_origin.json")
        stages.insert(1, (
            "recovery_audit",
            base + [str(project / "tools/prepare_numerical_recovery.py"), "audit",
                    "--original", origin["original"], "--destination", str(args.output.resolve()),
                    "--config", str(args.config.resolve()), "--require-all"],
            None,
        ))
    interrupted = []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda number, _frame: interrupted.append(number))
    started = time.perf_counter()
    with worker_lock(args.output / ".pipeline.lock"):
        for label, command, artifact in stages:
            validate_tools(project, args.analysis_freeze, protocol)
            receipt = args.output / "pipeline_receipts" / f"{label}.json"
            if artifact is not None and receipt.exists():
                previous = load_json(receipt)
                if previous["analysis_freeze_sha256"] != canonical_sha256(manifest) or previous[
                    "artifact_sha256"
                ] != file_sha256(artifact):
                    raise ValueError("completed stage receipt changed")
                continue
            if label == "stationary_analysis" and artifact.exists():
                # A crash after publishing the analysis but before its receipt
                # must not overwrite the result. Validate its full input binding.
                result = load_json(artifact)
                from neurodev_galaxy2.revision13 import jobs, validate_run

                current = [
                    validate_run(path, protocol=protocol)["run_sha256"]
                    for path in (args.output / "runs").glob("*/run.json")
                ]
                if (
                    len(current) != len(jobs(protocol))
                    or set(current) != set(result["run_sha256s"])
                    or result["analysis_tool_sha256"]
                    != file_sha256(project / "tools/analyze_discovery.py")
                ):
                    raise ValueError("unreceipted analysis does not match frozen inputs")
                code = 0
            else:
                save_json(
                    args.output / "pipeline_status.json",
                    {"stage": label, "status": "RUNNING", "galaxy2_advance_allowed": False},
                )
                code = run_stage(
                    command,
                    args.output / "pipeline_logs" / f"{label}.log",
                    args.max_seconds - (time.perf_counter() - started),
                    interrupted,
                )
            if code != 0:
                save_json(
                    args.output / "pipeline_status.json",
                    {
                        "stage": label,
                        "status": "PAUSED_RESUMABLE" if code == 2 else "FAILED",
                        "exit_code": code,
                        "galaxy2_advance_allowed": False,
                    },
                )
                return code
            if artifact is not None:
                load_json(artifact)
                save_json(
                    receipt,
                    {
                        "stage": label,
                        "artifact_sha256": file_sha256(artifact),
                        "analysis_freeze_sha256": canonical_sha256(manifest),
                    },
                )
        final = {
            "status": "COMPLETE_REQUIRES_SCIENTIFIC_REVIEW",
            "stages": [s[0] for s in stages],
            "elapsed_seconds_this_session": time.perf_counter() - started,
            "galaxy2_advance_allowed": False,
            "confirmatory_claims_allowed": False,
        }
        save_json(args.output / "pipeline_status.json", final)
        print(json.dumps(final))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
