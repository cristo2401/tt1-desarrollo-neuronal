#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workspace="$(cd "$project/.." && pwd)"
export PYTHONPATH="$project/src:$workspace/phase1/src:$workspace/phase2/src:$workspace/phase3/src:$workspace/phase3_5/src:$workspace/phase4/src:$workspace/phase4_5/src:$workspace/phase4_6/src:$workspace/phase4_7/src:$workspace/phase4_75/src:$workspace/phase4_8/src"
for command in preregister pilot train; do
  mamba run -n ml-repro-pytorch python -m neurodev_phase485.cli "$command" --project "$project"
done
