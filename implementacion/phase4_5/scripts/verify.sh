#!/usr/bin/env bash
set -euo pipefail

phase45_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$phase45_dir"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="../phase1/src:../phase2/src:../phase3/src:../phase3_5/src:../phase4/src:src"

mamba run -n ml-repro-pytorch ruff check src tests
mamba run -n ml-repro-pytorch mypy src
mamba run -n ml-repro-pytorch pytest -q
mamba run -n ml-repro-pytorch python -m neurodev_phase45.cli.validate \
  --config configs/canonical.yaml > artifacts/read_only_validation.json

echo "Phase 4.5 verificada sin entrenamiento."

