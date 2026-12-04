#!/usr/bin/env bash
set -euo pipefail
r8_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$r8_dir/../galaxy_5_2_r2/env.sh"
export PYTHONPATH="$r8_dir:$r8_dir/../galaxy_5_2_r7:$r8_dir/../galaxy_5_2_r6:$r8_dir/../galaxy_5_2_r5:$r8_dir/../galaxy_5_2_r4:$r8_dir/../galaxy_5_2_r3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$r8_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
