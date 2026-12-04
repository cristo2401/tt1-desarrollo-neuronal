#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT_ROOT=${GALAXY2_GATE_U_ROOT:-"$PROJECT_ROOT/artifacts/gate_u_discovery"}
CERTIFICATION=${GALAXY2_UPDATE_CERTIFICATION:-"$PROJECT_ROOT/artifacts/update_ir_certification/certification.json"}
GATE_S_ANALYSIS=${GALAXY2_GATE_S_ANALYSIS:-"$PROJECT_ROOT/artifacts/gate_s_discovery/analysis.json"}
MAX_WORKERS=${GALAXY2_MAX_WORKERS:-8}
MIN_FREE_VRAM_MIB=${GALAXY2_MIN_FREE_VRAM_MIB:-20000}

if [[ ${GALAXY2_ACKNOWLEDGE:-} != RETROSPECTIVE_NON_CONFIRMATORY_UPDATE_SEARCH ]]; then
  echo "Set GALAXY2_ACKNOWLEDGE=RETROSPECTIVE_NON_CONFIRMATORY_UPDATE_SEARCH" >&2
  exit 64
fi
if (( MAX_WORKERS < 1 || MAX_WORKERS > 12 )); then
  echo "GALAXY2_MAX_WORKERS must be in [1,12]" >&2
  exit 64
fi
STATUS=$(jq -er '.status' "$CERTIFICATION")
CERT_SHA=$(jq -er '.certification_sha256' "$CERTIFICATION")
if [[ $STATUS != OPTIMIZER_UPDATE_IR_VALIDATED_NOT_DISCOVERY ]]; then
  echo "Gate-U requires the full OptimizerUpdateIR certification" >&2
  exit 65
fi
GATE_S_PASS=$(jq -er '.gate_s_internal_pass' "$GATE_S_ANALYSIS")
if [[ $GATE_S_PASS != true ]]; then
  echo "Gate-U requires a passing internal Gate-S attribution analysis" >&2
  exit 65
fi
FREE_VRAM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)
if (( FREE_VRAM < MIN_FREE_VRAM_MIB )); then
  echo "Insufficient free VRAM: ${FREE_VRAM} MiB < ${MIN_FREE_VRAM_MIB} MiB" >&2
  exit 75
fi

mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/interrupted"
R2_WHEEL=$(find "$PROJECT_ROOT/vendor/r2_core" -maxdepth 1 -name '*.whl' -print -quit)
if [[ -z "$R2_WHEEL" || ! -f "$R2_WHEEL" ]]; then
  echo "R2 core wheel is missing" >&2
  exit 65
fi
export PYTHONPATH="$R2_WHEEL:$PROJECT_ROOT/src"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-isolation \
  --require-core-wheel >"$OUTPUT_ROOT/isolation_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-snapshot \
  >"$OUTPUT_ROOT/project_snapshot_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli manifest-gate-u \
  >"$OUTPUT_ROOT/campaign_manifest.json"
mapfile -t JOBS < <(jq -er '.jobs[] | [.seed,.method] | join("|")' \
  "$OUTPUT_ROOT/campaign_manifest.json")
if (( ${#JOBS[@]} != 144 )); then
  echo "Preregistered Gate-U manifest did not contain 144 jobs" >&2
  exit 65
fi
run_job() {
  IFS='|' read -r seed method <<<"$1"
  target="$OUTPUT_ROOT/runs/$seed/$method"
  log="$OUTPUT_ROOT/logs/${seed}_${method}.log"
  if [[ -f "$target/run.json" ]]; then
    return 0
  fi
  if [[ -e "$target" ]]; then
    interrupted="$OUTPUT_ROOT/interrupted/${seed}_${method}_$$"
    mv "$target" "$interrupted"
  fi
  "$PROJECT_ROOT/scripts/run_isolated_gate_u_lineage.sh" \
    "$target" "$seed" "$method" "$CERT_SHA" \
    "$PROJECT_ROOT/configs/gate_u_discovery.json" >"$log" 2>&1
}
export -f run_job
export OUTPUT_ROOT PROJECT_ROOT PYTHONPATH GALAXY2_ACKNOWLEDGE CERT_SHA
export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG OMP_NUM_THREADS MKL_NUM_THREADS
export OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS
printf '%s\n' "${JOBS[@]}" | xargs -P "$MAX_WORKERS" -I{} bash -c 'run_job "$@"' _ {}
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli analyze-update-search \
  --root "$OUTPUT_ROOT/runs" --output "$OUTPUT_ROOT/analysis.json" \
  >"$OUTPUT_ROOT/analysis.stdout.json"
echo "GALAXY.2 Gate-U discovery completed; external/factorial gates remain pending: $OUTPUT_ROOT"
