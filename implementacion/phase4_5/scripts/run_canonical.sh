#!/usr/bin/env bash
set -euo pipefail

phase45_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$phase45_dir"

export PYTHONPATH="../phase1/src:../phase2/src:../phase3/src:../phase3_5/src:../phase4/src:src"

mamba run -n ml-repro-pytorch python -m neurodev_phase45.cli.run_campaign \
  --config configs/canonical.yaml \
  --output artifacts/canonical \
  --device cuda
mamba run -n ml-repro-pytorch python -m neurodev_phase45.cli.analyze \
  --config configs/canonical.yaml \
  --campaign artifacts/canonical

