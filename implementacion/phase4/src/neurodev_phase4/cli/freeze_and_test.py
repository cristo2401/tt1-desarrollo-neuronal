"""Crea el freeze global o abre T_TEST una única vez después del freeze."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from omegaconf import OmegaConf

from neurodev_phase4.evaluation.neural_data import FashionEvolutionData
from neurodev_phase4.evaluation.sealed_test import create_global_freeze, run_sealed_test_once


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--campaign-root", type=Path, required=True)
    freeze.add_argument("--analysis-dir", type=Path, required=True)
    freeze.add_argument("--phase4-dir", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    test = subparsers.add_parser("test")
    test.add_argument("--freeze", type=Path, required=True)
    test.add_argument("--campaign-root", type=Path, required=True)
    test.add_argument("--config", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "freeze":
        result = create_global_freeze(
            args.campaign_root, args.analysis_dir, args.phase4_dir, args.output
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return
    config = cast(
        dict[str, Any], OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    )
    phase4_dir = args.config.resolve().parents[2]
    data_config = config["data"]
    data = FashionEvolutionData(
        (phase4_dir / data_config["data_dir"]).resolve(),
        (phase4_dir / data_config["split_manifest"]).resolve(),
        tuple(_pair(pair) for pair in data_config["evo_pairs"]),
        tuple(_pair(pair) for pair in data_config["meta_pairs"]),
    )
    torch.set_num_threads(int(config["runtime"]["cpu_threads"]))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    result = run_sealed_test_once(
        args.freeze,
        args.campaign_root,
        args.output,
        data,
        config,
        torch.device(args.device),
    )
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2, sort_keys=True))


def _pair(values: object) -> tuple[int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("class pairs must contain exactly two labels")
    return int(values[0]), int(values[1])


if __name__ == "__main__":
    main()
