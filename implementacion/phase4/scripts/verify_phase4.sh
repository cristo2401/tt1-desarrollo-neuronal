#!/usr/bin/env bash
set -euo pipefail

phase4_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$phase4_dir"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="../phase1/src:../phase2/src:../phase3/src:src"

if rg -n 'backward\s*\(|optimizer\.step\s*\(|\.cuda\s*\(' src \
  --glob '!**/evaluation/neural_lifetime.py'; then
  echo "Phase 4 contiene entrenamiento fuera del runner neuronal autorizado" >&2
  exit 1
fi

mamba run -n ml-repro-pytorch ruff check src tests \
  ../phase3/src/neurodev_phase3/controllers/development_heuristic.py \
  ../phase3/src/neurodev_phase3/homeostasis/manager.py \
  ../phase3/src/neurodev_phase3/regulation/adaptive_rules.py
mamba run -n ml-repro-pytorch mypy src
mamba run -n ml-repro-pytorch pytest -q
mamba run -n ml-repro-pytorch python -m neurodev_phase4.cli.validate_configs \
  --config-dir configs
mamba run -n ml-repro-pytorch python -m neurodev_phase4.cli.validate_foundation \
  --data-dir ../phase1/data/fashion-mnist --batch-size 64

echo "Fundación Phase 4 verificada en CPU; el runner neuronal no fue ejecutado."
