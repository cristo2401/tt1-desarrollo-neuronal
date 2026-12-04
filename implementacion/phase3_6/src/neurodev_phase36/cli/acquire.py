"""Ejecuta una vida de adquisición Phase 3.6; requiere --execute."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase36.experiments.acquisition import execute_acquisition, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("acquisition requires --execute")
    config = load_config(args.config.resolve(), tuple(args.override))
    run = execute_acquisition(config, args.project_dir.resolve())
    print(f"completed Phase 3.6 acquisition: {run}")


if __name__ == "__main__":
    main()
