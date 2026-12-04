#!/usr/bin/env bash
set -euo pipefail
g46r3_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g46r3_dir/../galaxy_4_6_r2/env.sh"
export PYTHONPATH="$g46r3_dir/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$g46r3_dir"
