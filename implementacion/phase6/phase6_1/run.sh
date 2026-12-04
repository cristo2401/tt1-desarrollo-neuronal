#!/usr/bin/env bash
set -euo pipefail
phase61_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
phase53_dir="$phase61_dir/../../phase5_GALAXY/galaxy_5/galaxy_5_3"
if [[ "${1:-}" == "test" ]]; then
    exec bash "$phase53_dir/run.sh" -m pytest -q -p no:cacheprovider "$phase61_dir/test61.py"
fi
exec bash "$phase53_dir/run.sh" "$phase61_dir/run61.py" "$@"
