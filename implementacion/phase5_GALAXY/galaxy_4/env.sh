#!/usr/bin/env bash
set -euo pipefail
galaxy4_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
galaxy_base="$(dirname -- "$galaxy4_dir")"
cd "$galaxy4_dir"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$galaxy4_dir/src:$galaxy_base/galaxy_3_5/revisions/r2/src:$galaxy_base/galaxy_3_5/revisions/r1/src:$galaxy_base/galaxy_3_5/revisions/r1/numerical_correction/src:$galaxy_base/galaxy_3_5/src:$galaxy_base/galaxy_3/src:$galaxy_base/galaxy_3/revisions/r1/src:$galaxy_base/galaxy_3/revisions/r2/src:$galaxy_base/galaxy_3/revisions/r3/src:$galaxy_base/galaxy_2/revisions/r1_4_r2:$galaxy_base/galaxy_2/vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:$galaxy_base/galaxy_2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
