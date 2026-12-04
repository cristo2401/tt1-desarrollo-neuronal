"""CLI unificada de Phase 4.6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

from neurodev_phase46.analysis import analyze_campaign
from neurodev_phase46.campaign import load_campaign
from neurodev_phase46.finalize import create_final_freeze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "preregister",
            "pilot",
            "discover",
            "evaluate",
            "merge",
            "prune",
            "analyze",
            "finalize",
        ),
    )
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=4)
    args = parser.parse_args()
    project = args.project.resolve()
    config_path = (args.config or project / "configs" / "canonical.yaml").resolve()
    campaign = load_campaign(project, config_path, args.device)
    result: dict[str, Any]
    if args.command == "preregister":
        result = campaign.preregister()
    elif args.command == "pilot":
        result = campaign.run_pilot()
    elif args.command == "discover":
        result = campaign.run_discovery()
    elif args.command == "evaluate":
        result = campaign.run_evaluation_shard(args.shard_index, args.shard_count)
    elif args.command == "merge":
        result = campaign.merge_evaluation(args.shard_count)
    elif args.command == "prune":
        result = campaign.run_pruning_probe()
    elif args.command == "analyze":
        result = analyze_campaign(project / "artifacts" / "canonical", campaign.config)
    else:
        config = cast(
            dict[str, Any],
            OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
        )
        result = create_final_freeze(project, config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

