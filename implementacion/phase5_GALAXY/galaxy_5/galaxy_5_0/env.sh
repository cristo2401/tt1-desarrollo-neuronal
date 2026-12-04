#!/usr/bin/env bash
set -euo pipefail
g50_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g50_dir/../../galaxy_4_6_r3/env.sh"
export PYTHONPATH="$g50_dir/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$g50_dir"
