"""Ejecuta o reanuda el piloto o campaña canónica Phase 4.5."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from omegaconf import OmegaConf

from neurodev_phase45.campaign import CausalCampaign


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/canonical.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    project = args.config.resolve().parents[1]
    config = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(args.config), resolve=True))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(int(config["runtime"]["cpu_threads"]))
    torch.set_num_interop_threads(1)
    if bool(config["runtime"]["deterministic"]):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    summary = CausalCampaign(project, config, args.output.resolve(), device, pilot=args.pilot).run()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
