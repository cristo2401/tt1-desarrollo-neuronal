#!/usr/bin/env bash
set -euo pipefail

phase5_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$phase5_dir"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="../phase1/src:../phase2/src:../phase3/src:../phase4/src:src"

if rg -n 'backward\s*\(|optimizer\.step\s*\(|\.cuda\s*\(' src tests \
  -g '!src/neurodev_phase5/experiments/**' -g '!tests/experiments/**'; then
  echo "La fundación read-only de Phase 5 contiene una actualización/GPU prohibida" >&2
  exit 1
fi

mamba run -n ml-repro-pytorch ruff check src tests
mamba run -n ml-repro-pytorch mypy src
mamba run -n ml-repro-pytorch pytest -q
mamba run -n ml-repro-pytorch python -m neurodev_phase5.cli.validate_configs \
  --config-dir configs
mamba run -n ml-repro-pytorch python -m neurodev_phase5.cli.validate_foundation \
  --data-root ../phase1/data --batch-size 16

echo "Fundación Phase 5 y tests puros de campaña verificados; no se ejecutó entrenamiento."
