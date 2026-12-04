#!/usr/bin/env bash
set -euo pipefail
g51_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g51_dir/../galaxy_5_0/env.sh"
export PYTHONPATH="$g51_dir/src:$PYTHONPATH"
cd "$g51_dir"
