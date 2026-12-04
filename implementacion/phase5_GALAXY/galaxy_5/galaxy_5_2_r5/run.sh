#!/usr/bin/env bash
set -euo pipefail
r5_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$r5_dir/../galaxy_5_2_r2/env.sh"
export PYTHONPATH="$r5_dir:$r5_dir/../galaxy_5_2_r4:$r5_dir/../galaxy_5_2_r3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$r5_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
