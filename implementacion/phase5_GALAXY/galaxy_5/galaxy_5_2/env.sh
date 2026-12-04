#!/usr/bin/env bash
set -euo pipefail
g52_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g52_dir/../galaxy_5_1/env.sh"
export PYTHONPATH="$g52_dir/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$g52_dir"
