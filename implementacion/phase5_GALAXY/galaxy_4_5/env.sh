#!/usr/bin/env bash
set -euo pipefail
g45_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$g45_dir/../galaxy_4/dna_pilot/env.sh"
export PYTHONPATH="$g45_dir/src:$PYTHONPATH"
cd "$g45_dir"
