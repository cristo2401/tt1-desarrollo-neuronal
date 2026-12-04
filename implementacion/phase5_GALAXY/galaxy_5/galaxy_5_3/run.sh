#!/usr/bin/env bash
set -euo pipefail
phase_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_dir/../galaxy_5_2_r2/env.sh"
for revision in {3..13}; do
    export PYTHONPATH="$phase_dir/../galaxy_5_2_r$revision:$PYTHONPATH"
done
export PYTHONPATH="$phase_dir:$PYTHONPATH" CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$phase_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
