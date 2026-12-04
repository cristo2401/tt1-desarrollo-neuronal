"""Genera el análisis final de las tres pasadas Phase 3.6."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase36.analysis import analyze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--relearning", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = analyze(
        args.registry.resolve(),
        args.frozen.resolve(),
        args.relearning.resolve(),
        args.output_dir.resolve(),
    )
    print(f"Phase 3.6 analysis: {output}")


if __name__ == "__main__":
    main()
