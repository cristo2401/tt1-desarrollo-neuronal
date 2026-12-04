"""Congela los 60 runs canónicos de Phase 3.6 antes de abrir validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase36.experiments.frozen import freeze_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("freeze requires --execute")
    marker = freeze_registry(args.registry.resolve(), args.output_dir.resolve())
    print(f"Phase 3.6 frozen marker: {marker}")


if __name__ == "__main__":
    main()
