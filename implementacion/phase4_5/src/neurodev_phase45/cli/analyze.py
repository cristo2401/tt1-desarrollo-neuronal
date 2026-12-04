"""Genera análisis e informe científico de una campaña Phase 4.5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

from neurodev_phase45.analysis import analyze_campaign


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/canonical.yaml"))
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    config = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(args.config), resolve=True))
    result = analyze_campaign(args.campaign.resolve(), config)
    print(
        json.dumps(
            {"gate": result["gate"], "analysis_sha256": result["analysis_sha256"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
