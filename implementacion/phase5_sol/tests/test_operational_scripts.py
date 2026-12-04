from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
ARENA_SCRIPT = ROOT / "scripts" / "run_arena_pilots.sh"
RESOURCE_SCRIPT = ROOT / "scripts" / "run_resource_controls_v12.sh"


def test_operational_scripts_are_valid_closed_and_offline() -> None:
    syntax = subprocess.run(
        ["bash", "-n", str(ARENA_SCRIPT), str(RESOURCE_SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert syntax.returncode == 0, syntax.stderr
    arena = ARENA_SCRIPT.read_text(encoding="utf-8")
    resource = RESOURCE_SCRIPT.read_text(encoding="utf-8")
    for source in (arena, resource):
        assert "PHASE5SOL_MAX_WORKERS:-12" in source
        assert "OMP_NUM_THREADS=1" in source
        assert "MKL_NUM_THREADS=1" in source
        assert "HF_HUB_OFFLINE=1" in source
        assert "50901 50902 50903 50904 50905 50906" in source
        assert "--steps 240 --batch-size 64" in source
        assert "output root is not empty" in source
    assert "50997" not in arena
    assert "SOL_FULL_T2 SOL_T1 SOL_NO_PATTERN_SHAM" in arena
    assert "analyze-discovery" in arena
    assert "STATIC_PARAM_MATCHED" in resource
    assert "STATIC_COMPUTE_MATCHED" in resource
    assert "analyze-resource-controls" in resource
    assert "--bootstrap-resamples 10000 --bootstrap-seed 5900731" in resource


def test_operational_scripts_refuse_without_explicit_acknowledgement(
    tmp_path: Path,
) -> None:
    environment = dict(os.environ)
    environment.pop("PHASE5SOL_ACKNOWLEDGE", None)
    environment["PHASE5SOL_OUTPUT_ROOT"] = str(tmp_path / "must_not_exist")
    for script in (ARENA_SCRIPT, RESOURCE_SCRIPT):
        completed = subprocess.run(
            [str(script)],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        assert completed.returncode == 64
        assert "REFUSED" in completed.stderr
    assert not (tmp_path / "must_not_exist").exists()
