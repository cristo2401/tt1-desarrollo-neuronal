"""Ejecuta una campaña neuronal Phase 4 preinscrita."""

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
from neurodev_phase4.evolution.neural_campaign import NeuralEvolutionCampaign


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/neural_evolution.yaml"),
    )
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    config = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(args.config), resolve=True),
    )
    phase4_dir = args.config.resolve().parents[2]
    data_config = config["data"]
    data = FashionEvolutionData(
        (phase4_dir / data_config["data_dir"]).resolve(),
        (phase4_dir / data_config["split_manifest"]).resolve(),
        tuple(_pair(pair) for pair in data_config["evo_pairs"]),
        tuple(_pair(pair) for pair in data_config["meta_pairs"]),
    )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(int(config["runtime"]["cpu_threads"]))
    torch.set_num_interop_threads(1)
    if bool(config["runtime"]["deterministic"]):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    generations = (
        int(args.generations)
        if args.generations is not None
        else int(config["evolution"]["generations"])
    )
    summary = NeuralEvolutionCampaign(
        config,
        data,
        device,
        args.output_dir,
        condition=args.condition,
        seed=args.seed,
        generations=generations,
    ).run()
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def _pair(values: object) -> tuple[int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("class pairs must contain exactly two labels")
    return int(values[0]), int(values[1])


if __name__ == "__main__":
    main()
