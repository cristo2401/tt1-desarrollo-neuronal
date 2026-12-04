from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def test_core_only_wheel_excludes_legacy_and_sealed_modules(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts" / "build_r2_core_wheel.py"),
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["legacy_modules_included"] is False
    assert payload["sealed_programs_included"] is False
    assert any(name.endswith("neurodev_galaxy1_core/verify.py") for name in payload["files"])


def test_bwrap_physically_hides_workspace_and_sealed_suite(tmp_path: Path) -> None:
    output = tmp_path / "isolation.json"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts" / "verify_r2_search_isolation.py"),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["network_unshared"] is True
    assert payload["workspace_mounted"] is False
    assert payload["sealed_suite_mounted"] is False
