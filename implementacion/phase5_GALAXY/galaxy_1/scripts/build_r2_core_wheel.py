#!/usr/bin/env python3
"""Build a core-only wheel that physically excludes legacy and sealed programs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    source = project / "src" / "neurodev_galaxy1" / "r2"
    output = arguments.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="galaxy1-r2-wheel-") as temporary_name:
        temporary = Path(temporary_name)
        package = temporary / "src" / "neurodev_galaxy1_core"
        shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (temporary / "pyproject.toml").write_text(
            """[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "neurodev-galaxy1-core"
version = "0.2.0"
requires-python = ">=3.11"
dependencies = ["numpy", "torch"]

[tool.setuptools.packages.find]
where = ["src"]
""",
            encoding="utf-8",
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--disable-pip-version-check",
                "--wheel-dir",
                str(output),
                str(temporary),
            ],
            check=True,
        )
    wheels = sorted(output.glob("neurodev_galaxy1_core-0.2.0-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("core-only build did not produce exactly one wheel")
    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as archive:
        files = sorted(archive.namelist())
    prohibited = ("templates", "benchmark", "sealed", "runner", "grammar")
    if any(any(word in filename.lower() for word in prohibited) for filename in files):
        raise RuntimeError("core-only wheel leaked a prohibited historical/sealed module")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    manifest = {
        "schema": "phase5-galaxy1-r2-core-wheel-v1",
        "wheel": wheel.name,
        "wheel_sha256": digest,
        "files": files,
        "legacy_modules_included": False,
        "sealed_programs_included": False,
    }
    manifest_path = output / "MANIFEST.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite manifest: {manifest_path}")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
