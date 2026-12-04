#!/usr/bin/env bash
set -euo pipefail

phase4_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$phase4_dir"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="../phase1/src:../phase2/src:../phase3/src:src"

mamba run -n ml-repro-pytorch ruff check src tests
mamba run -n ml-repro-pytorch mypy src
mamba run -n ml-repro-pytorch pytest -q
mamba run -n ml-repro-pytorch python -m neurodev_phase4.cli.run_neural_evolution --help >/dev/null

echo "Implementación neuronal Phase 4 verificada sin actualizar pesos."
