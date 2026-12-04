#!/usr/bin/env bash
set -euo pipefail

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${phase_root}"

mamba run -n ml-repro-pytorch env PYTHONPATH=src pytest -q
mamba run -n ml-repro-pytorch ruff check src tests
mamba run -n ml-repro-pytorch env MYPYPATH=src mypy --strict src

