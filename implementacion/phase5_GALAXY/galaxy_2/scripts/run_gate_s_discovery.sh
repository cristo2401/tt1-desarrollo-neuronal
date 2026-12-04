#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT_ROOT=${GALAXY2_GATE_S_ROOT:-"$PROJECT_ROOT/artifacts/gate_s_discovery"}
MAX_WORKERS=${GALAXY2_MAX_WORKERS:-8}
MIN_FREE_VRAM_MIB=${GALAXY2_MIN_FREE_VRAM_MIB:-20000}

if [[ ${GALAXY2_ACKNOWLEDGE:-} != RETROSPECTIVE_NON_CONFIRMATORY_SEARCH ]]; then
  echo "Set GALAXY2_ACKNOWLEDGE=RETROSPECTIVE_NON_CONFIRMATORY_SEARCH" >&2
  exit 64
fi
if (( MAX_WORKERS < 1 || MAX_WORKERS > 12 )); then
  echo "GALAXY2_MAX_WORKERS must be in [1,12]" >&2
  exit 64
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
"$PROJECT_ROOT/scripts/verify_search_isolation.sh" >"$OUTPUT_ROOT/isolation_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-snapshot \
  >"$OUTPUT_ROOT/project_snapshot_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-dependencies \
  >"$OUTPUT_ROOT/dependency_audit.json"
GALAXY2_DEPENDENCY_LOCK_SHA256=$(jq -er '.dependency_lock_sha256' "$OUTPUT_ROOT/dependency_audit.json")
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli manifest-gate-s \
  >"$OUTPUT_ROOT/campaign_manifest.json"
mapfile -t JOBS < <(jq -er '.jobs[] | [.seed,.method,.mechanism,.stratum] | join("|")' \
  "$OUTPUT_ROOT/campaign_manifest.json")
if (( ${#JOBS[@]} != 288 )); then
  echo "Preregistered Gate-S manifest did not contain 288 jobs" >&2
  exit 65
fi

run_job() {
  IFS='|' read -r seed method mechanism stratum <<<"$1"
  target="$OUTPUT_ROOT/runs/$seed/$method/$mechanism/$stratum"
  log="$OUTPUT_ROOT/logs/${seed}_${method}_${mechanism}_${stratum}.log"
  if [[ -f "$target/run.json" ]]; then
    return 0
  fi
  if [[ -e "$target" ]]; then
    interrupted="$OUTPUT_ROOT/interrupted/${seed}_${method}_${mechanism}_${stratum}_$$"
    mv "$target" "$interrupted"
  fi
  "$PROJECT_ROOT/scripts/run_isolated_gate_s_lineage.sh" \
    "$target" "$seed" "$method" "$mechanism" "$stratum" >"$log" 2>&1
}
export -f run_job
export OUTPUT_ROOT PROJECT_ROOT PYTHONPATH GALAXY2_ACKNOWLEDGE
export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG OMP_NUM_THREADS MKL_NUM_THREADS
export OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS
export GALAXY2_DEPENDENCY_LOCK_SHA256
printf '%s\n' "${JOBS[@]}" | xargs -P "$MAX_WORKERS" -I{} bash -c 'run_job "$@"' _ {}

mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli analyze-search \
  --root "$OUTPUT_ROOT/runs" --output "$OUTPUT_ROOT/analysis.json" \
  >"$OUTPUT_ROOT/analysis.stdout.json"
echo "GALAXY.2 Gate-S discovery completed; claims remain non-confirmatory: $OUTPUT_ROOT"
