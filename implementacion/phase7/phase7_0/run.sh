#!/usr/bin/env bash
set -euo pipefail
phase70_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runner="$phase70_dir/../../phase5_GALAXY/galaxy_5/galaxy_5_3/run.sh"
if [[ "${1:-}" == test ]]; then
    shift
    exec bash "$runner" -m pytest -q -p no:cacheprovider "$phase70_dir/test70.py" "$@"
fi
exec bash "$runner" "$phase70_dir/campaign70.py" "$@"
