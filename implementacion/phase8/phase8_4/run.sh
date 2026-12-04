#!/usr/bin/env bash
set -euo pipefail
stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$stage/../.." && pwd)"
gx="$root/phase5_GALAXY/galaxy_5"
source "$gx/galaxy_5_2_r2/env.sh"
for revision in {3..13}; do export PYTHONPATH="$gx/galaxy_5_2_r$revision:$PYTHONPATH"; done
export PYTHONPATH="$stage:$stage/../phase8_3_r4:$stage/../phase8_3_r3:$stage/../phase8_3_r2:$stage/../phase8_3_r1:$stage/../phase8_3:$stage/../phase8_2:$stage/../phase8_1_r4:$stage/../phase8_1_r3:$stage/../phase8_1_r2:$stage/../phase8_1_r1:$stage/../phase8_1:$stage/../phase8_0:$root/phase4/src:$root/phase7/phase7_2_r4:$root/phase7/phase7_2_r3:$root/phase7/phase7_2_r2:$root/phase7/phase7_2_r1:$root/phase7/phase7_2:$root/phase7/phase7_1:$root/phase7/phase7_0:$gx/galaxy_5_3:$PYTHONPATH"
py="${TT1_PYTHON:-python}"
cd "$stage"
if [[ "${1:-}" == python ]]; then
    shift
    exec "$py" -B "$@"
fi
if [[ "${1:-}" == test ]]; then
    shift
    exec "$py" -B -m pytest -q --disable-warnings -p no:cacheprovider test_m8.py "$@"
fi
exec "$py" -B campana84.py "$@"
