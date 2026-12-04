from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

SEEDS = (50_901, 50_902, 50_903, 50_904, 50_905, 50_906)
SCRIPT = Path(__file__).parents[1] / "scripts" / "verify_v12_rerun.py"


def test_verifier_excludes_only_runtime_and_wall_time(tmp_path: Path) -> None:
    canonical = tmp_path / "canonical"
    rerun = tmp_path / "rerun"
    canonical.mkdir()
    rerun.mkdir()
    for seed in SEEDS:
        _write_run(canonical, seed, runtime_marker="canonical", wall_seconds=1.0)
        _write_run(rerun, seed, runtime_marker="rerun", wall_seconds=99.0)
    output = tmp_path / "exact.json"
    exact = _run_verifier(canonical, rerun, output)
    assert exact.returncode == 0, exact.stderr
    report = _object(output)
    assert report["status"] == "EXACT_MATCH"
    assert report["excluded_payload_paths"] == ["runtime", "resources.wall_seconds"]
    assert report["no_other_payload_exclusions"] is True

    changed_path = rerun / f"{SEEDS[0]}_SOL_FULL_T2.json"
    changed = _object(changed_path)
    resources = cast(dict[str, object], changed["resources"])
    resources["peak_vram_bytes"] = 999
    changed_path.write_text(json.dumps(changed), encoding="utf-8")
    mismatch_output = tmp_path / "payload_mismatch.json"
    mismatch = _run_verifier(canonical, rerun, mismatch_output)
    assert mismatch.returncode == 1
    mismatch_report = _object(mismatch_output)
    assert mismatch_report["status"] == "MISMATCH"
    runs = cast(list[object], mismatch_report["runs"])
    first = cast(dict[str, object], runs[0])
    differences = cast(list[object], first["scientific_differences"])
    assert any(
        cast(dict[str, object], item)["path"] == "$.resources.peak_vram_bytes"
        for item in differences
    )


def test_verifier_detects_non_byte_exact_checkpoint(tmp_path: Path) -> None:
    canonical = tmp_path / "canonical"
    rerun = tmp_path / "rerun"
    canonical.mkdir()
    rerun.mkdir()
    for seed in SEEDS:
        _write_run(canonical, seed, runtime_marker="same", wall_seconds=1.0)
        _write_run(rerun, seed, runtime_marker="same", wall_seconds=1.0)
    checkpoint = rerun / f"{SEEDS[-1]}_SOL_FULL_T2.pt"
    checkpoint.write_bytes(b"different checkpoint bytes")
    _write_sidecar(checkpoint)
    output = tmp_path / "checkpoint_mismatch.json"
    completed = _run_verifier(canonical, rerun, output)
    assert completed.returncode == 1
    report = _object(output)
    assert report["status"] == "MISMATCH"
    rows = cast(list[object], report["runs"])
    last = cast(dict[str, object], rows[-1])
    assert last["checkpoint_byte_exact"] is False
    assert last["scientific_payload_match"] is True


def _write_run(
    root: Path,
    seed: int,
    *,
    runtime_marker: str,
    wall_seconds: float,
) -> None:
    stem = f"{seed}_SOL_FULL_T2"
    payload = {
        "schema": "phase5-sol-arena-pilot-v1",
        "status": "TECHNICAL_DISCOVERY_ONLY",
        "scientific_claims_allowed": False,
        "seed": seed,
        "condition": "SOL_FULL_T2",
        "curves": {"train_discovery": [{"step": 0.0, "score": 0.5}]},
        "resources": {
            "device": "cuda",
            "wall_seconds": wall_seconds,
            "peak_vram_bytes": 123,
        },
        "runtime": {"marker": runtime_marker},
    }
    (root / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")
    checkpoint = root / f"{stem}.pt"
    checkpoint.write_bytes(f"checkpoint-{seed}".encode())
    _write_sidecar(checkpoint)


def _write_sidecar(checkpoint: Path) -> None:
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    payload = {
        "schema": "phase5-sol-checkpoint-hash-v1",
        "checkpoint": checkpoint.name,
        "sha256": digest,
        "bytes": checkpoint.stat().st_size,
    }
    checkpoint.with_suffix(".pt.sha256.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _run_verifier(
    canonical: Path, rerun: Path, output: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--canonical-root",
            str(canonical),
            "--rerun-root",
            str(rerun),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def _object(path: Path) -> dict[str, object]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return {str(key): value for key, value in raw.items()}
