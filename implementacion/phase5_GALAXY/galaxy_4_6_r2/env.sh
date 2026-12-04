#!/usr/bin/env bash
set -euo pipefail
g46r2_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g46r2_dir/../galaxy_4_6_r1/env.sh"
export PYTHONPATH="$g46r2_dir/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
cd "$g46r2_dir"
