#!/usr/bin/env bash
set -euo pipefail
stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
gx="$stage/../../phase5_GALAXY/galaxy_5"
source "$gx/galaxy_5_2_r2/env.sh"
for revision in {3..13}; do export PYTHONPATH="$gx/galaxy_5_2_r$revision:$PYTHONPATH"; done
export PYTHONPATH="$stage:$stage/../phase7_2_r3:$stage/../phase7_2_r2:$stage/../phase7_2_r1:$stage/../phase7_2:$stage/../phase7_1:$stage/../phase7_0:$gx/galaxy_5_3:$PYTHONPATH" CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${TT1_PYTHON:-python}"
if [[ "${1:-}" == test ]]; then
    shift
    exec "$py" -B -m pytest -q -p no:cacheprovider "$stage/test_r4.py" "$@"
fi
exec "$py" -B "$stage/campaign_r4.py" "$@"
