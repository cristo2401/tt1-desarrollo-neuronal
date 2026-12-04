#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PHASE1_ROOT="$(cd "${PROJECT_ROOT}/../phase1" && pwd)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="${PHASE1_ROOT}/src:${PROJECT_ROOT}/src"

cd "${PROJECT_ROOT}"
mamba run -n ml-repro-pytorch ruff check src tests scripts
mamba run -n ml-repro-pytorch mypy src
mamba run -n ml-repro-pytorch pytest -q -m "not training and not gpu"
mamba run -n ml-repro-pytorch python -m neurodev_phase2.cli.validate_configs \
  --config-dir "${PROJECT_ROOT}/configs"
mamba run -n ml-repro-pytorch python -m neurodev_phase2.cli.validate_engine \
  --data-dir "${PHASE1_ROOT}/data/fashion-mnist" \
  --output "${PROJECT_ROOT}/artifacts/non_training_validation.json"
mamba run -n ml-repro-pytorch python "${PROJECT_ROOT}/scripts/audit_training_pilot.py" \
  --project-dir "${PROJECT_ROOT}" \
  --registry "${PROJECT_ROOT}/artifacts/p2_pilot_20260819/registry.json" \
  --output "${PROJECT_ROOT}/artifacts/p2_pilot_20260819/audit.json" >/dev/null
