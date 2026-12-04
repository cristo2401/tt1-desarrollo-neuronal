from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from neurodev_phase55.trial_bank import read_records

from neurodev_phase585.analysis import analyze
from neurodev_phase585.stress import run_campaign


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--phase58", required=True, type=Path)
    run.add_argument("--controller", required=True, type=Path)
    run.add_argument("--bank", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--device", default="cuda")
    report = sub.add_parser("analyze")
    report.add_argument("--root", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        result = run_campaign(
            phase58_root=args.phase58,
            controller_path=args.controller,
            reference_records=read_records(args.bank),
            output_root=args.output,
            device=torch.device(args.device),
        )
    else:
        result = analyze(args.root, args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

