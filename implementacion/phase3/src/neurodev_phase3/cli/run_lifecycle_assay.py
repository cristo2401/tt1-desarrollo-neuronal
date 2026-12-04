"""Ejecuta el control entrenado de dormancia y compactación de un módulo nulo."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from neurodev_phase3.experiments.lifecycle_assay import execute_lifecycle_assay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = execute_lifecycle_assay(args.output, torch.device(args.device))
    print(f"lifecycle assay completed: {output}")


if __name__ == "__main__":
    main()
