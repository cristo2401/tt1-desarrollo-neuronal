"""Command-line interface for GALAXY.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .analysis import analyze_campaign
from .runner import load_config, source_tree_sha256, upstream_provenance, write_campaign


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neurodev-galaxy0")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run the locked GALAXY.0 discovery campaign")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    analyze = subparsers.add_parser("analyze", help="analyze a completed campaign")
    analyze.add_argument("--campaign", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    subparsers.add_parser("audit", help="print source and upstream provenance")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "run":
        config = load_config(arguments.config)
        payload = write_campaign(
            arguments.output_root,
            config,
            device=torch.device(arguments.device),
        )
    elif arguments.command == "analyze":
        payload = analyze_campaign(arguments.campaign, output_path=arguments.output)
    elif arguments.command == "audit":
        payload = {
            "source_tree_sha256": source_tree_sha256(),
            "upstream": upstream_provenance(),
        }
    else:  # pragma: no cover
        raise AssertionError(arguments.command)
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
