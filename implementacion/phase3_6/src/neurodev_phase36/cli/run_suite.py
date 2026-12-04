"""Campaña canónica reanudable de adquisición Phase 3.6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from neurodev_phase36.experiments.acquisition import CONDITIONS, execute_acquisition, load_config
from neurodev_phase36.io import sha256_file, write_json

STREAMS = ("text20_ci4", "har_ci3", "cifar100_ci5")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--stream", choices=(*STREAMS, "all"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[5101, 5102, 5103, 5104, 5105])
    parser.add_argument("--registry", type=Path, default=Path("artifacts/canonical_registry.json"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("canonical acquisition suite requires --execute")
    project = args.project_dir.resolve()
    registry_path = _resolve(project, args.registry)
    registry = _load_registry(registry_path)
    streams = STREAMS if args.stream == "all" else (args.stream,)
    for stream in streams:
        config_path = project / "configs" / f"{stream}.yaml"
        for seed in args.seeds:
            for condition in CONDITIONS:
                key = f"{stream}:{seed}:{condition}"
                if args.resume and _registered(registry, key) is not None:
                    continue
                config = load_config(
                    config_path,
                    (f"runtime.seed={seed}", f"condition={condition}"),
                )
                run = execute_acquisition(config, project)
                summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
                registry.setdefault("runs", {})[key] = {
                    "stream": stream,
                    "seed": seed,
                    "condition": condition,
                    "run_id": summary["run_id"],
                    "run_dir": str(run.resolve()),
                    "summary_sha256": sha256_file(run / "summary.json"),
                }
                registry["schema_version"] = "3.6.0"
                registry["canonical_seeds"] = [5101, 5102, 5103, 5104, 5105]
                write_json(registry_path, registry)
    print(f"Phase 3.6 registry: {registry_path}")


def _load_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": "3.6.0", "runs": {}}
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _registered(registry: dict[str, Any], key: str) -> Path | None:
    entry = cast(dict[str, Any], registry.get("runs", {})).get(key)
    if not isinstance(entry, dict):
        return None
    path = Path(str(entry["run_dir"]))
    if not (path / "summary.json").is_file() or not (path / "final.pt").is_file():
        return None
    if sha256_file(path / "summary.json") != entry["summary_sha256"]:
        raise ValueError(f"registered summary changed for {key}")
    return path


def _resolve(project: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project / path).resolve()


if __name__ == "__main__":
    main()
