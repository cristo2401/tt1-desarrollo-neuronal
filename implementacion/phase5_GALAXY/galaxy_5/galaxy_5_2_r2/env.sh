#!/usr/bin/env bash
set -euo pipefail
g52r2_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g52r2_dir/../galaxy_5_2/env.sh"
export PYTHONPATH="$g52r2_dir/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$g52r2_dir"
