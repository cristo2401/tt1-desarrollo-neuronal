"""Congela las 12 vidas preinscritas antes de abrir validation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, cast

from neurodev_phase365.experiments.acquisition import CONDITIONS
from neurodev_phase365.io import read_json, sha256_file, write_json

EXPECTED_SEEDS = (6501, 6502, 6503)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--registry", type=Path, default=Path("artifacts/canonical_registry.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("freeze requires --execute")
    project = args.project_dir.resolve()
    registry_path = _resolve(project, args.registry)
    output = _resolve(project, args.output_dir)
    registry = read_json(registry_path)
    runs = cast(dict[str, Any], registry.get("runs", {}))
    expected = {f"{seed}:{condition}" for seed in EXPECTED_SEEDS for condition in CONDITIONS}
    if set(runs) != expected:
        raise ValueError(f"expected exactly {len(expected)} canonical runs, found {len(runs)}")
    source_hashes: set[str] = set()
    protocol_hashes: set[str] = set()
    run_ids: list[str] = []
    for key in sorted(expected):
        entry = cast(dict[str, Any], runs[key])
        run = Path(str(entry["run_dir"]))
        if sha256_file(run / "summary.json") != entry["summary_sha256"]:
            raise ValueError(f"summary hash mismatch: {key}")
        summary = read_json(run / "summary.json")
        manifest = read_json(run / "manifest.json")
        if summary.get("validation_accessed") or manifest.get("validation_accessed"):
            raise ValueError(f"validation already accessed: {key}")
        source_hashes.add(str(manifest["source_tree_sha256"]))
        protocol_hashes.add(str(manifest["protocol_sha256"]))
        run_ids.append(str(entry["run_id"]))
    if len(source_hashes) != 1 or len(protocol_hashes) != 1:
        raise ValueError("canonical lives do not share source/protocol hash")
    output.mkdir(parents=True, exist_ok=False)
    marker = {
        "schema_version": "3.65.0",
        "frozen_at_unix": time.time(),
        "registry": str(registry_path),
        "registry_sha256": sha256_file(registry_path),
        "run_ids": sorted(run_ids),
        "source_tree_sha256": next(iter(source_hashes)),
        "protocol_sha256": next(iter(protocol_hashes)),
        "validation_access_count": 0,
        "validation_result_sha256": None,
    }
    write_json(output / "PHASE365_FROZEN.json", marker)
    print(output / "PHASE365_FROZEN.json")


def _resolve(project: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project / path).resolve()


if __name__ == "__main__":
    main()
