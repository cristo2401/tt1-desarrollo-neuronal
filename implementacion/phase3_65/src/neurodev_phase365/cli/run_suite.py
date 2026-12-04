"""Campaña reanudable de adquisición heterogénea Phase 3.65."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import torch

from neurodev_phase365.experiments.acquisition import (
    CONDITIONS,
    execute_acquisition,
    load_config,
)
from neurodev_phase365.io import read_json, sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/canonical.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[6501, 6502, 6503])
    parser.add_argument("--registry", type=Path, default=Path("artifacts/canonical_registry.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("suite requires --execute")
    project = args.project_dir.resolve()
    config_path = _resolve(project, args.config)
    registry_path = _resolve(project, args.registry)
    config = load_config(config_path)
    registry = read_json(registry_path) if registry_path.is_file() else {"runs": {}}
    runs = cast(dict[str, Any], registry.setdefault("runs", {}))
    for seed in args.seeds:
        for condition in CONDITIONS:
            key = f"{seed}:{condition}"
            if args.resume and _valid_entry(runs.get(key)):
                continue
            run_dir = execute_acquisition(
                config,
                project,
                condition=condition,
                seed=seed,
                device=torch.device(args.device),
            )
            summary = read_json(run_dir / "summary.json")
            runs[key] = {
                "seed": seed,
                "condition": condition,
                "run_id": summary["run_id"],
                "run_dir": str(run_dir.resolve()),
                "summary_sha256": sha256_file(run_dir / "summary.json"),
            }
            registry.update(
                {
                    "schema_version": "3.65.0",
                    "canonical_seeds": [6501, 6502, 6503],
                    "conditions": list(CONDITIONS),
                    "config_sha256": sha256_file(config_path),
                }
            )
            write_json(registry_path, registry)
    print(f"Phase 3.65 registry: {registry_path}")


def _valid_entry(raw: object) -> bool:
    if not isinstance(raw, dict):
        return False
    run = Path(str(raw.get("run_dir", "")))
    if not (run / "summary.json").is_file() or not (run / "final.pt").is_file():
        return False
    if sha256_file(run / "summary.json") != raw.get("summary_sha256"):
        raise ValueError(f"registered summary changed: {run}")
    return True


def _resolve(project: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project / path).resolve()


if __name__ == "__main__":
    main()
