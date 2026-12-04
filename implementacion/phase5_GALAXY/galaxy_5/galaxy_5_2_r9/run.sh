#!/usr/bin/env bash
set -euo pipefail
r9_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$r9_dir/../galaxy_5_2_r2/env.sh"
export PYTHONPATH="$r9_dir:$r9_dir/../galaxy_5_2_r8:$r9_dir/../galaxy_5_2_r7:$r9_dir/../galaxy_5_2_r6:$r9_dir/../galaxy_5_2_r5:$r9_dir/../galaxy_5_2_r4:$r9_dir/../galaxy_5_2_r3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$r9_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
