#!/usr/bin/env bash
set -euo pipefail

phase35_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$phase35_dir"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="../phase1/src:../phase2/src:../phase3/src:src"

mamba run -n ml-repro-pytorch ruff check src tests
mamba run -n ml-repro-pytorch mypy src
mamba run -n ml-repro-pytorch pytest -q

mamba run -n ml-repro-pytorch python - <<'PY'
from pathlib import Path

assert Path("configs/cifar10_capacity.yaml").is_file()
runner = Path("src/neurodev_phase35/experiments/runner.py").read_text(encoding="utf-8")
assert "load_sealed_test" not in runner
print("Phase 3.5 verified without CUDA, training, or sealed-test access.")
PY
