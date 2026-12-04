"""Prepara y audita el split CIFAR-10 de Phase 3.5 sin tocar el test oficial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurodev_phase35.data.cifar10 import prepare_manifest
from neurodev_phase35.experiments.runner import load_config, validate_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    project = args.project_dir.resolve()
    config = load_config(args.config)
    validate_config(config)
    data_root = _resolve(project, str(config["data"]["data_root"]))
    output = _resolve(project, str(config["data"]["split_manifest"]))
    if not args.execute:
        print(json.dumps({"status": "VALIDATED", "would_write": str(output)}, indent=2))
        return
    manifest = prepare_manifest(
        data_root,
        output,
        seed=int(config["data"]["split_seed"]),
        train_fraction=float(config["data"]["train_fraction"]),
        development_fraction=float(config["data"]["development_fraction"]),
        validation_fraction=float(config["data"]["validation_fraction"]),
    )
    print(
        json.dumps(
            {
                "status": "PREPARED_WITH_TEST_SEALED",
                "path": str(output),
                "manifest_hash": manifest.manifest_hash,
                "sizes": {
                    "train": len(manifest.train_indices),
                    "development": len(manifest.development_indices),
                    "validation": len(manifest.validation_indices),
                },
                "channel_mean": manifest.channel_mean,
                "channel_std": manifest.channel_std,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _resolve(project: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()


if __name__ == "__main__":
    main()
