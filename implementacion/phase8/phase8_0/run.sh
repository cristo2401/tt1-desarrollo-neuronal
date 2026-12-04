#!/usr/bin/env bash
set -euo pipefail
stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$stage/../.." && pwd)"
gx="$root/phase5_GALAXY/galaxy_5"
source "$gx/galaxy_5_2_r2/env.sh"
for revision in {3..13}; do export PYTHONPATH="$gx/galaxy_5_2_r$revision:$PYTHONPATH"; done
export PYTHONPATH="$stage:$root/phase4/src:$root/phase7/phase7_2_r4:$root/phase7/phase7_2_r3:$root/phase7/phase7_2_r2:$root/phase7/phase7_2_r1:$root/phase7/phase7_2:$root/phase7/phase7_1:$root/phase7/phase7_0:$gx/galaxy_5_3:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${TT1_PYTHON:-python}"
cd "$stage"
case "${1:-run}" in
    test) shift; exec "$py" -B -m pytest -q -p no:cacheprovider test80.py "$@" ;;
    audit) shift; exec "$py" -B audit80.py "$@" ;;
    report) shift; exec "$py" -B report80.py "$@" ;;
    run) if (( $# )); then shift; fi; exec "$py" -B pilot80.py "$@" ;;
    *) echo "Uso: run.sh {test|audit|run|report}" >&2; exit 2 ;;
esac
