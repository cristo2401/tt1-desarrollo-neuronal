"""Analiza el registro canónico multidominio y opcionalmente congela antes del test."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase35.analysis.multidomain import analyze_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = analyze_registry(
        args.registry.resolve(), args.output_dir.resolve(), freeze=args.freeze
    )
    print(f"multidomain analysis: {result}")


if __name__ == "__main__":
    main()
