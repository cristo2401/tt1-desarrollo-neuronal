#!/usr/bin/env bash
set -euo pipefail
diagnostic_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$diagnostic_dir/../galaxy_5_2_r2/env.sh"
export PYTHONPATH="$diagnostic_dir:$diagnostic_dir/../galaxy_5_2_r3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$diagnostic_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
