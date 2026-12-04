#!/usr/bin/env bash
set -euo pipefail
task_r3_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$task_r3_dir/../r2/env.sh"
export PYTHONPATH="$task_r3_dir/src:$(pwd)/src:$(pwd)/../r1/src:$(pwd)/../r1/numerical_correction/src:$(pwd)/../../src:$(pwd)/../../../galaxy_3/src:$(pwd)/../../../galaxy_3/revisions/r1/src:$(pwd)/../../../galaxy_3/revisions/r2/src:$(pwd)/../../../galaxy_3/revisions/r3/src:$(pwd)/../../../galaxy_2/revisions/r1_4_r2:$(pwd)/../../../galaxy_2/vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:$(pwd)/../../../galaxy_2/src"
cd "$task_r3_dir"
