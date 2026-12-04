from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from neurodev_phase589.analysis import analyze
from neurodev_phase589.campaign import run_campaign_subset, run_recovery_subset


def _seeds(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "recover"):
        command = sub.add_parser(name)
        command.add_argument("--seeds", required=True, type=_seeds)
        command.add_argument("--source-root", required=True, type=Path)
        command.add_argument("--data-root", required=True, type=Path)
        command.add_argument("--output-root", required=True, type=Path)
        command.add_argument("--device", default="cuda")
    report = sub.add_parser("analyze")
    report.add_argument("--root", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        result = run_campaign_subset(
            seeds=args.seeds,
            source_root=args.source_root,
            data_root=args.data_root,
            output_root=args.output_root,
            device=torch.device(args.device),
        )
    elif args.command == "recover":
        result = run_recovery_subset(
            seeds=args.seeds,
            source_root=args.source_root,
            data_root=args.data_root,
            output_root=args.output_root,
            device=torch.device(args.device),
        )
    else:
        result = analyze(args.root, args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
