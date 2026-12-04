#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT_ROOT=${GALAXY2_SMOKE_ROOT:-"$PROJECT_ROOT/artifacts/technical_smoke"}
DEVICE=${GALAXY2_SMOKE_DEVICE:-cuda}
R2_WHEEL=$(find "$PROJECT_ROOT/vendor/r2_core" -maxdepth 1 -name '*.whl' -print -quit)
if [[ -z "$R2_WHEEL" || ! -f "$R2_WHEEL" ]]; then
  echo "R2 core wheel is missing" >&2
  exit 65
fi
export PYTHONPATH="$R2_WHEEL:$PROJECT_ROOT/src"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Refusing to overwrite smoke root: $OUTPUT_ROOT" >&2
  exit 73
fi
mkdir -p "$OUTPUT_ROOT"

CERTIFY_ARGS=()
if [[ $DEVICE == cpu ]]; then
  CERTIFY_ARGS+=(--skip-cuda)
elif [[ $DEVICE != cuda ]]; then
  echo "GALAXY2_SMOKE_DEVICE must be cpu or cuda" >&2
  exit 64
fi

mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-isolation \
  --require-core-wheel >"$OUTPUT_ROOT/isolation_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-snapshot \
  >"$OUTPUT_ROOT/project_snapshot_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-dependencies \
  >"$OUTPUT_ROOT/dependency_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli certify-update-ir \
  "${CERTIFY_ARGS[@]}" --output "$OUTPUT_ROOT/update_certification.json" \
  >"$OUTPUT_ROOT/update_certification.stdout.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli search-lineage \
  --device "$DEVICE" --output-root "$OUTPUT_ROOT/gate_s/run" \
  >"$OUTPUT_ROOT/gate_s.stdout.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli analyze-search \
  --root "$OUTPUT_ROOT/gate_s" --output "$OUTPUT_ROOT/gate_s_analysis.json" \
  --bootstrap-replicates 100 >"$OUTPUT_ROOT/gate_s_analysis.stdout.json"

CERT_SHA=$(jq -er '.certification_sha256' "$OUTPUT_ROOT/update_certification.json")
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli search-update-lineage \
  --device "$DEVICE" --certification-sha256 "$CERT_SHA" \
  --output-root "$OUTPUT_ROOT/gate_u/run" >"$OUTPUT_ROOT/gate_u.stdout.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli analyze-update-search \
  --root "$OUTPUT_ROOT/gate_u" --output "$OUTPUT_ROOT/gate_u_analysis.json" \
  --bootstrap-replicates 100 >"$OUTPUT_ROOT/gate_u_analysis.stdout.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli evaluate-gate \
  --gate-s-analysis "$OUTPUT_ROOT/gate_s_analysis.json" \
  --update-ir-certification "$OUTPUT_ROOT/update_certification.json" \
  --gate-u-analysis "$OUTPUT_ROOT/gate_u_analysis.json" \
  --output "$OUTPUT_ROOT/gate_decision.json" >"$OUTPUT_ROOT/gate_decision.stdout.json"

echo "GALAXY.2 technical smoke completed: $OUTPUT_ROOT"
