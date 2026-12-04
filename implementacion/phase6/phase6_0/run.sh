#!/usr/bin/env bash
set -euo pipefail
phase60_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
phase53_dir="$phase60_dir/../../phase5_GALAXY/galaxy_5/galaxy_5_3"
export CUDA_VISIBLE_DEVICES=""
if [[ "${1:-}" == "test" ]]; then
    exec bash "$phase53_dir/run.sh" -m pytest -q -p no:cacheprovider "$phase60_dir/test60.py"
fi
exec bash "$phase53_dir/run.sh" "$phase60_dir/run60.py" "$@"
