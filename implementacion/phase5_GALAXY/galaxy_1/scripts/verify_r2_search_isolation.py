#!/usr/bin/env python3
"""Prove that a bwrap search process sees only the R2 core package."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if shutil.which("bwrap") is None:
        raise RuntimeError("bubblewrap is required for physical sealed-suite isolation")
    project = Path(__file__).resolve().parents[1]
    source = project / "src" / "neurodev_galaxy1" / "r2"
    sealed = project.parent / "galaxy_1_sealed"
    if not sealed.is_dir():
        raise FileNotFoundError(sealed)
    with tempfile.TemporaryDirectory(prefix="galaxy1-r2-isolation-") as temporary_name:
        temporary = Path(temporary_name)
        package_root = temporary / "core"
        target = package_root / "neurodev_galaxy1_core"
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        probe = temporary / "probe.py"
        probe.write_text(
            """import importlib.util, json, pathlib, sys
import neurodev_galaxy1_core
sealed = pathlib.Path(sys.argv[1])
print(json.dumps({
    'core_imported': neurodev_galaxy1_core.__version__ == '0.2.0',
    'legacy_templates_visible': importlib.util.find_spec('neurodev_galaxy1') is not None,
    'sealed_path_visible': sealed.exists(),
}))
""",
            encoding="utf-8",
        )
        python = Path(sys.executable).resolve()
        environment_root = python.parents[1]
        command = [
            "bwrap",
            "--unshare-net",
            "--die-with-parent",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
        ]
        if Path("/lib64").exists():
            command.extend(("--ro-bind", "/lib64", "/lib64"))
        command.extend(
            (
                "--ro-bind",
                str(environment_root),
                "/runtime",
                "--ro-bind",
                str(package_root),
                "/core",
                "--ro-bind",
                str(probe),
                "/probe.py",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--setenv",
                "PYTHONPATH",
                "/core",
                str(Path("/runtime") / python.relative_to(environment_root)),
                "/probe.py",
                str(sealed),
            )
        )
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                "bubblewrap isolation probe failed: "
                f"stdout={completed.stdout!r}, stderr={completed.stderr!r}"
            )
        observed = json.loads(completed.stdout)
    expected = {
        "core_imported": True,
        "legacy_templates_visible": False,
        "sealed_path_visible": False,
    }
    if observed != expected:
        raise RuntimeError(f"sealed isolation failed: {observed}")
    payload = {
        "schema": "phase5-galaxy1-r2-isolation-audit-v1",
        "bubblewrap": shutil.which("bwrap"),
        **observed,
        "network_unshared": True,
        "workspace_mounted": False,
        "sealed_suite_host_path": str(sealed),
        "sealed_suite_mounted": False,
        "observed": observed,
    }
    output = arguments.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps(payload, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
