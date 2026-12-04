from __future__ import annotations

import hashlib
import json
from pathlib import Path

from neurodev_phase5sol1.cli import main
from neurodev_phase5sol1.snapshot import (
    RUNTIME_DEPENDENCY_MANIFEST,
    RUNTIME_DEPENDENCY_PATHS,
    RUNTIME_DEPENDENCY_SCHEMA,
    SNAPSHOT_DIRECTORIES,
    SNAPSHOT_ROOT_FILES,
)


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "phase5_sol_1"
    for directory in SNAPSHOT_DIRECTORIES:
        (root / directory).mkdir(parents=True)
        (root / directory / "surface.txt").write_text(directory, encoding="utf-8")
    for filename in SNAPSHOT_ROOT_FILES:
        (root / filename).write_text(filename, encoding="utf-8")
    dependencies = []
    for index, relative in enumerate(RUNTIME_DEPENDENCY_PATHS):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"PINNED_{index} = True\n", encoding="utf-8")
        dependencies.append(
            {"path": relative, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        )
    (root / RUNTIME_DEPENDENCY_MANIFEST).write_text(
        json.dumps({"schema": RUNTIME_DEPENDENCY_SCHEMA, "dependencies": dependencies}),
        encoding="utf-8",
    )
    return root


def test_freeze_and_verify_commands(tmp_path: Path) -> None:
    root = _project(tmp_path)
    output = root / "configs" / "freeze.json"
    assert (
        main(
            [
                "freeze-project",
                "--project-root",
                str(root),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["excluded_paths"] == ["configs/freeze.json"]
    assert (
        main(
            [
                "verify-project",
                "--project-root",
                str(root),
                "--snapshot",
                str(output),
            ]
        )
        == 0
    )
