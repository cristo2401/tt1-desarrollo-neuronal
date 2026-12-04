"""Agrega campañas Phase 4 pretest y genera el informe científico."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurodev_phase4.analysis.campaign_analysis import analyze_campaigns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_campaigns(args.campaign_root, args.output_dir)
    print(json.dumps(result["g3"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
