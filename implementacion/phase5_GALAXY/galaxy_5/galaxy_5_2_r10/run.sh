#!/usr/bin/env bash
set -euo pipefail
phase_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$phase_dir/.."
source "$root_dir/galaxy_5_2_r2/env.sh"
export PYTHONPATH="$phase_dir:$root_dir/galaxy_5_2_r9:$root_dir/galaxy_5_2_r8:$root_dir/galaxy_5_2_r7:$root_dir/galaxy_5_2_r6:$root_dir/galaxy_5_2_r5:$root_dir/galaxy_5_2_r4:$root_dir/galaxy_5_2_r3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$phase_dir"
exec "${TT1_PYTHON:-python}" -B "$@"
