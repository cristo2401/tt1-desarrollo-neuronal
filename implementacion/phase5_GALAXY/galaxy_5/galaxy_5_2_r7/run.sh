#!/usr/bin/env bash
set -euo pipefail
r7_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$r7_dir/../galaxy_5_2_r2/env.sh"
export PYTHONPATH="$r7_dir:$r7_dir/../galaxy_5_2_r6:$r7_dir/../galaxy_5_2_r5:$r7_dir/../galaxy_5_2_r4:$r7_dir/../galaxy_5_2_r3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$r7_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
