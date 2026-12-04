#!/usr/bin/env bash
set -euo pipefail
r3_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$r3_dir/../galaxy_5_2_r2/env.sh"
cd "$r3_dir"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${TT1_PYTHON:-python}" -B "$@"
