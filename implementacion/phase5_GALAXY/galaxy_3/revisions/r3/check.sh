#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$task_dir/env.sh" -m pytest -q tests ../r2/tests ../r1/tests ../r1/interface \
  ../r1/analysis ../../tests ../../interface ../../../galaxy_2/tests \
  ../../../galaxy_2/revisions/r1_4_r2/tests
