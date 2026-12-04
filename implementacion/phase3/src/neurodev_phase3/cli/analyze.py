"""Genera el artefacto estadístico canónico de Phase 3."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase3.analysis.summarize import summarize_phase3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lifecycle-assay", type=Path, required=True)
    parser.add_argument("--stress-run", type=Path, required=True)
    args = parser.parse_args()
    output = summarize_phase3(args.runs_dir, args.output, args.lifecycle_assay, args.stress_run)
    print(f"Phase 3 analysis completed: {output}")


if __name__ == "__main__":
    main()
