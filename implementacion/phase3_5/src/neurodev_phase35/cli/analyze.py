"""Agrega runs Phase 3.5 por validation; opcionalmente congela antes del test."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase35.analysis.summarize import summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    output = summarize(
        args.runs_dir.resolve(),
        args.output_dir.resolve(),
        tuple(args.seeds),
        freeze=args.freeze,
    )
    print(f"analysis completed: {output}")


if __name__ == "__main__":
    main()
