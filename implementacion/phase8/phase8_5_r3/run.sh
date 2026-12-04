#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$here/../phase8_5_r2:$here/../phase8_5_r1:$here/../phase8_5:$here/../../phase1/src:${PYTHONPATH:-}"
exec "$here/../phase8_4/run.sh" python "$here/$1.py" "${@:2}"
