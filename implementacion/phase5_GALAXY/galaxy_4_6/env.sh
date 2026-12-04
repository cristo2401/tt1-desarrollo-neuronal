#!/usr/bin/env bash
set -euo pipefail
g46_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g46_dir/../galaxy_4_5/env.sh"
export PYTHONPATH="$g46_dir/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
cd "$g46_dir"
