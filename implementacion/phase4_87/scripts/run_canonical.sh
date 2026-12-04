#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$project/src:$project/../phase1/src:$project/../phase2/src:$project/../phase3/src:$project/../phase3_5/src:$project/../phase4/src:$project/../phase4_5/src:$project/../phase4_6/src:$project/../phase4_7/src:$project/../phase4_75/src:$project/../phase4_8/src:$project/../phase4_85/src:$project/../phase4_86/src"
python -m neurodev_phase487.cli preregister --project "$project"
python -m neurodev_phase487.cli pilot --project "$project"
python -m neurodev_phase487.cli train --project "$project"
