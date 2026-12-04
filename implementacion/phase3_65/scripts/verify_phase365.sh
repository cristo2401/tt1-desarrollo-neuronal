#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$project_dir/src:$project_dir/../phase3_5/src:$project_dir/../phase1/src:$project_dir/../phase2/src:$project_dir/../phase3/src"

mamba run -n ml-repro-pytorch ruff check "$project_dir/src" "$project_dir/tests"
mamba run -n ml-repro-pytorch mypy --config-file "$project_dir/pyproject.toml" "$project_dir/src"
mamba run -n ml-repro-pytorch pytest -q "$project_dir/tests"
