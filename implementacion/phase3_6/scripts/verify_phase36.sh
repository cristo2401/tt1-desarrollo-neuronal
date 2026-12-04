#!/usr/bin/env bash
set -euo pipefail

phase36_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$phase36_dir"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="../phase1/src:../phase2/src:../phase3/src:../phase3_5/src:../phase5/src:src"

mamba run -n ml-repro-pytorch ruff check src tests
mamba run -n ml-repro-pytorch mypy src
mamba run -n ml-repro-pytorch pytest -q

mamba run -n ml-repro-pytorch python - <<'PY'
from pathlib import Path

protocol = Path("docs/PROTOCOL.md")
assert protocol.is_file()
text = Path("src/neurodev_phase36/experiments/acquisition.py").read_text(encoding="utf-8")
assert '"validation"' not in text.split("def evaluate_task", 1)[0]
print("Phase 3.6 verified without CUDA, training, or validation access.")
PY
