#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PROJECT_DIR/src" \
  mamba run -n ml-repro-pytorch ruff check "$PROJECT_DIR/src" "$PROJECT_DIR/tests" \
  "$PROJECT_DIR/scripts/download_fashion_mnist.py" \
  "$PROJECT_DIR/scripts/audit_fashion_mnist.py" \
  "$PROJECT_DIR/scripts/audit_training_pilot.py" \
  "$PROJECT_DIR/scripts/download_benchmark_suite.py" \
  "$PROJECT_DIR/scripts/resume_verified_ranges.py"

CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PROJECT_DIR/src" \
  mamba run -n ml-repro-pytorch mypy "$PROJECT_DIR/src/neurodev"

CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PROJECT_DIR/src" \
  mamba run -n ml-repro-pytorch pytest -m 'not training and not gpu' "$PROJECT_DIR/tests"

CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PROJECT_DIR/src" \
  mamba run -n ml-repro-pytorch python -m neurodev.cli.train \
  --project-dir "$PROJECT_DIR" \
  --config "$PROJECT_DIR/configs/experiment/sup_static_small.yaml"
