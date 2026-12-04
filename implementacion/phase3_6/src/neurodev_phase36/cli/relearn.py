"""Ejecuta la tercera pasada de reaprendizaje Phase 3.6."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from neurodev_phase36.experiments.relearning import execute_relearning_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("relearning requires --execute")
    output = execute_relearning_registry(
        args.registry.resolve(),
        args.output.resolve(),
        args.project_dir.resolve(),
        torch.device(args.device),
        resume=args.resume,
    )
    print(f"Phase 3.6 relearning: {output}")


if __name__ == "__main__":
    main()
