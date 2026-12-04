#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$task_dir"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="src:../r1/src:../r1/interface:../r1/analysis:../../src:../../interface:../../../galaxy_2/revisions/r1_4_r2:../../../galaxy_2/vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:../../../galaxy_2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${TT1_PYTHON:-python}" -m pytest -q \
  tests ../r1/tests ../r1/interface ../r1/analysis ../../tests ../../interface \
  ../../../galaxy_2/tests ../../../galaxy_2/revisions/r1_4_r2/tests
