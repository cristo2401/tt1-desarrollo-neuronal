#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=
export PYTHONPATH="../phase1/src:../phase2/src:src"

mamba run -n ml-repro-pytorch env CUDA_VISIBLE_DEVICES= \
  PYTHONPATH="$PYTHONPATH" ruff check src tests
mamba run -n ml-repro-pytorch env CUDA_VISIBLE_DEVICES= \
  PYTHONPATH="$PYTHONPATH" mypy src
mamba run -n ml-repro-pytorch env CUDA_VISIBLE_DEVICES= \
  PYTHONPATH="$PYTHONPATH" pytest -q -m 'not training and not gpu'
mamba run -n ml-repro-pytorch env CUDA_VISIBLE_DEVICES= \
  PYTHONPATH="$PYTHONPATH" python -m neurodev_phase3.cli.validate_configs \
  --config-dir configs
mamba run -n ml-repro-pytorch env CUDA_VISIBLE_DEVICES= \
  PYTHONPATH="$PYTHONPATH" python -m neurodev_phase3.cli.validate_foundation \
  --data-dir ../phase1/data/fashion-mnist \
  --batch-size 64 \
  --output artifacts/phase3_read_only_validation.json
