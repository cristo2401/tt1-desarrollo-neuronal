#!/usr/bin/env bash
set -euo pipefail
r1_dir="$(cd -- "$(dirname -- "$BASH_SOURCE")" && pwd)"
source "$r1_dir/../../env.sh"
export PYTHONPATH="$r1_dir/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
cd "$r1_dir"
