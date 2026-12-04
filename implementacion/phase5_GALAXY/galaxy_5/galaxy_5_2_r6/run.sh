#!/usr/bin/env bash
set -euo pipefail
r6_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$r6_dir/../galaxy_5_2_r2/env.sh"
export PYTHONPATH="$r6_dir:$r6_dir/../galaxy_5_2_r5:$r6_dir/../galaxy_5_2_r4:$r6_dir/../galaxy_5_2_r3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$r6_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
