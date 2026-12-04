"""CLI canónica Phase 4.86."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurodev_phase486.analysis import analyze
from neurodev_phase486.campaign import load_campaign
from neurodev_phase486.finalize import finalize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "preregister",
            "pilot",
            "train",
            "evaluate",
            "merge",
            "prune",
            "analyze",
            "finalize",
        ),
    )
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    args = parser.parse_args()
    project = args.project.resolve()
    campaign = load_campaign(project, args.config)
    if args.command == "preregister":
        result = campaign.preregister()
    elif args.command == "pilot":
        result = campaign.run_pilot()
    elif args.command == "train":
        result = campaign.train_controller_genome()
    elif args.command == "evaluate":
        result = campaign.run_evaluation_shard(args.shard_index, args.shard_count)
    elif args.command == "merge":
        result = campaign.merge(args.shard_count)
    elif args.command == "prune":
        result = campaign.run_pruning_probe()
    elif args.command == "analyze":
        result = analyze(project / "artifacts" / "canonical", campaign.config)
    else:
        result = finalize(project, campaign.config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
