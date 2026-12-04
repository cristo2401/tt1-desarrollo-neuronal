"""CLI for GALAXY.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .analysis import analyze_campaign
from .runner import load_config, source_tree_sha256, upstream_provenance, write_campaign


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neurodev-galaxy1")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--output-root", required=True, type=Path)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--campaign", required=True, type=Path)
    analyze.add_argument("--output", required=True, type=Path)
    subparsers.add_parser("audit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        payload = write_campaign(
            args.output_root, load_config(args.config), device=torch.device(args.device)
        )
    elif args.command == "analyze":
        payload = analyze_campaign(args.campaign, output_path=args.output)
    elif args.command == "audit":
        payload = {"source_tree_sha256": source_tree_sha256(), "upstream": upstream_provenance()}
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
