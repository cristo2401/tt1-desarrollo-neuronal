"""CLI reproducible de Phase 5.8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from neurodev_phase55.trial_bank import read_records

from neurodev_phase58.experiments import run_canonical_campaign, run_discovery_campaign


def _device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def _discover(arguments: argparse.Namespace) -> None:
    selection = run_discovery_campaign(
        controller_path=arguments.controller,
        reference_records=read_records(arguments.bank),
        output_root=arguments.output,
        device=_device(arguments.device),
    )
    print(json.dumps(selection))


def _canonical(arguments: argparse.Namespace) -> None:
    manifest = run_canonical_campaign(
        selection_path=arguments.selection,
        controller_path=arguments.controller,
        reference_records=read_records(arguments.bank),
        output_root=arguments.output,
        device=_device(arguments.device),
    )
    print(json.dumps(manifest))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    discover = subparsers.add_parser("discover")
    discover.add_argument("--bank", required=True, type=Path)
    discover.add_argument("--controller", required=True, type=Path)
    discover.add_argument("--output", required=True, type=Path)
    discover.add_argument("--device", default="cuda")
    discover.set_defaults(handler=_discover)
    canonical = subparsers.add_parser("canonical")
    canonical.add_argument("--bank", required=True, type=Path)
    canonical.add_argument("--controller", required=True, type=Path)
    canonical.add_argument("--selection", required=True, type=Path)
    canonical.add_argument("--output", required=True, type=Path)
    canonical.add_argument("--device", default="cuda")
    canonical.set_defaults(handler=_canonical)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()

