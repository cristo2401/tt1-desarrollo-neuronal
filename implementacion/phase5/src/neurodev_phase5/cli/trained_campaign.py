"""CLI de la campaña entrenada Phase 5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from neurodev_phase5.experiments.analysis import analyze_campaign, finalize_campaign
from neurodev_phase5.experiments.campaign import Phase5Campaign


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "discovery",
            "pilot",
            "preregister",
            "structural-shard",
            "structural-merge",
            "reinit-shard",
            "reinit-merge",
            "cifar-shard",
            "cifar-merge",
            "analyze",
            "finalize",
        ),
    )
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("campaign/canonical.yaml"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar10")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=3)
    args = parser.parse_args()
    project = args.project.resolve()
    config = args.config if args.config.is_absolute() else project / args.config
    campaign = Phase5Campaign(project, config, torch.device(args.device))
    if args.action == "discovery":
        result = campaign.run_discovery()
    elif args.action == "pilot":
        result = campaign.run_pilot()
    elif args.action == "preregister":
        result = campaign.preregister()
    elif args.action == "structural-shard":
        result = campaign.run_structural_shard(args.shard_index, args.shard_count)
    elif args.action == "structural-merge":
        result = campaign.merge_structural(args.shard_count)
    elif args.action == "reinit-shard":
        result = campaign.run_reinitialization_shard(args.shard_index, args.shard_count)
    elif args.action == "reinit-merge":
        result = campaign.merge_reinitialization(args.shard_count)
    elif args.action == "cifar-shard":
        result = campaign.run_cifar_shard(args.dataset, args.shard_index, args.shard_count)
    elif args.action == "cifar-merge":
        result = campaign.merge_cifar(args.dataset, args.shard_count)
    elif args.action == "analyze":
        result = analyze_campaign(campaign)
    else:
        result = finalize_campaign(campaign)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
