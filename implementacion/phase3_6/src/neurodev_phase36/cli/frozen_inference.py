"""Segunda pasada: inferencia congelada, con apertura única de validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from neurodev_phase36.experiments.frozen import execute_frozen_inference, preflight

UNLOCK = "I_UNDERSTAND_PHASE36_VALIDATION_IS_SINGLE_USE"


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
        raise PermissionError("invalid Phase 3.6 unlock phrase")
    marker = preflight(args.marker.resolve())
    if not args.execute:
        print(json.dumps({"status": "READY_BUT_STILL_SEALED", **marker}, sort_keys=True))
        return
    output = execute_frozen_inference(
        args.marker.resolve(),
        args.output.resolve(),
        args.project_dir.resolve(),
        torch.device(args.device),
    )
    print(f"Phase 3.6 frozen inference completed once: {output}")


if __name__ == "__main__":
    main()
