"""Abre validation Phase 3.65 una sola vez después del freeze global."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from neurodev_phase365.experiments.frozen import execute_frozen_inference

UNLOCK = "I_UNDERSTAND_PHASE365_VALIDATION_IS_SINGLE_USE"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unlock", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.unlock != UNLOCK:
        raise PermissionError("invalid validation unlock phrase")
    if not args.execute:
        print("Preflight OK: validation was not opened (add --execute).")
        return
    execute_frozen_inference(
        args.marker.resolve(),
        args.output.resolve(),
        args.project_dir.resolve(),
        torch.device(args.device),
    )


if __name__ == "__main__":
    main()
