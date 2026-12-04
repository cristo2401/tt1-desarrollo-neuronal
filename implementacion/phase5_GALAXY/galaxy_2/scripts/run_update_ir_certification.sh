#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT=${GALAXY2_UPDATE_CERTIFICATION_OUTPUT:-"$PROJECT_ROOT/artifacts/update_ir_certification/certification.json"}
if [[ ${GALAXY2_ACKNOWLEDGE:-} != TECHNICAL_UPDATE_IR_CERTIFICATION ]]; then
  echo "Set GALAXY2_ACKNOWLEDGE=TECHNICAL_UPDATE_IR_CERTIFICATION" >&2
  exit 64
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite certification: $OUTPUT" >&2
  exit 73
fi
R2_WHEEL=$(find "$PROJECT_ROOT/vendor/r2_core" -maxdepth 1 -name '*.whl' -print -quit)
if [[ -z "$R2_WHEEL" || ! -f "$R2_WHEEL" ]]; then
  echo "R2 core wheel is missing" >&2
  exit 65
fi
export PYTHONPATH="$R2_WHEEL:$PROJECT_ROOT/src"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-snapshot >/dev/null
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli certify-update-ir \
  --canonical --output "$OUTPUT"
