#!/usr/bin/env bash
set -euo pipefail
dna_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$dna_dir/../revisions/r1/env.sh"
export PYTHONPATH="$dna_dir/src:$PYTHONPATH"
cd "$dna_dir"
