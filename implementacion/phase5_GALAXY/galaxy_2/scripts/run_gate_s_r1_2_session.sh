#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT_ROOT=${GALAXY2_GATE_S_ROOT:-"$PROJECT_ROOT/artifacts/gate_s_discovery_r1_2"}
CAMPAIGN_CONFIG="$PROJECT_ROOT/configs/gate_s_discovery_r1_2.json"
SNAPSHOT="$PROJECT_ROOT/configs/project_snapshot_prerun_r1_2.json"
MAX_WORKERS=${GALAXY2_MAX_WORKERS:-8}
SESSION_JOBS=${GALAXY2_SESSION_JOBS:-8}
MIN_FREE_VRAM_MIB=${GALAXY2_MIN_FREE_VRAM_MIB:-20000}

if [[ ${GALAXY2_ACKNOWLEDGE:-} != RETROSPECTIVE_NON_CONFIRMATORY_SEARCH ]]; then
  echo "Set GALAXY2_ACKNOWLEDGE=RETROSPECTIVE_NON_CONFIRMATORY_SEARCH" >&2
  exit 64
fi
if (( MAX_WORKERS < 1 || MAX_WORKERS > 12 )); then
  echo "GALAXY2_MAX_WORKERS must be in [1,12]" >&2
  exit 64
fi
if (( SESSION_JOBS < 1 || SESSION_JOBS > MAX_WORKERS )); then
  echo "GALAXY2_SESSION_JOBS must be in [1,GALAXY2_MAX_WORKERS]" >&2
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
  --snapshot "$SNAPSHOT" >"$OUTPUT_ROOT/project_snapshot_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli audit-dependencies \
  >"$OUTPUT_ROOT/dependency_audit.json"
GALAXY2_DEPENDENCY_LOCK_SHA256=$(jq -er '.dependency_lock_sha256' "$OUTPUT_ROOT/dependency_audit.json")

STAGE=interim
if [[ -f "$OUTPUT_ROOT/analysis_interim.json" ]]; then
  if [[ $(jq -r '.sequential_decision' "$OUTPUT_ROOT/analysis_interim.json") == EXPAND_TO_FULL_MATRIX ]]; then
    STAGE=full
  else
    echo "R1.2 interim gate passed; no expansion jobs are authorized."
    exit 0
  fi
fi

mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli manifest-gate-s \
  --campaign-config "$CAMPAIGN_CONFIG" --stage "$STAGE" \
  >"$OUTPUT_ROOT/campaign_manifest_${STAGE}.json"
mapfile -t ALL_JOBS < <(jq -er '.jobs[] | [.seed,.method,.mechanism,.stratum] | join("|")' \
  "$OUTPUT_ROOT/campaign_manifest_${STAGE}.json")
EXPECTED_JOBS=144
if [[ $STAGE == full ]]; then
  EXPECTED_JOBS=288
fi
if (( ${#ALL_JOBS[@]} != EXPECTED_JOBS )); then
  echo "R1.2 $STAGE manifest has ${#ALL_JOBS[@]} jobs, expected $EXPECTED_JOBS" >&2
  exit 65
fi

declare -a SESSION_QUEUE=()
for job in "${ALL_JOBS[@]}"; do
  IFS='|' read -r seed method mechanism stratum <<<"$job"
  target="$OUTPUT_ROOT/runs/$seed/$method/$mechanism/$stratum"
  if [[ -f "$target/run.json" ]]; then
    continue
  fi
  SESSION_QUEUE+=("$job")
  if (( ${#SESSION_QUEUE[@]} == SESSION_JOBS )); then
    break
  fi
done

run_session_job() {
  IFS='|' read -r seed method mechanism stratum <<<"$1"
  target="$OUTPUT_ROOT/runs/$seed/$method/$mechanism/$stratum"
  log="$OUTPUT_ROOT/logs/${seed}_${method}_${mechanism}_${stratum}.log"
  if [[ -f "$target/run.json" ]]; then
    return 0
  fi
  if [[ -e "$target" ]]; then
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    interrupted="$OUTPUT_ROOT/interrupted/${seed}_${method}_${mechanism}_${stratum}_${stamp}_$$"
    mv "$target" "$interrupted"
  fi
  "$PROJECT_ROOT/scripts/run_isolated_gate_s_r1_2_lineage.sh" \
    "$target" "$seed" "$method" "$mechanism" "$stratum" >"$log" 2>&1
}

if (( ${#SESSION_QUEUE[@]} > 0 )); then
  export -f run_session_job
  export OUTPUT_ROOT PROJECT_ROOT PYTHONPATH GALAXY2_ACKNOWLEDGE
  export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG OMP_NUM_THREADS MKL_NUM_THREADS
  export OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS GALAXY2_DEPENDENCY_LOCK_SHA256
  printf '%s\n' "${SESSION_QUEUE[@]}" \
    | xargs -P "$MAX_WORKERS" -I{} bash -c 'run_session_job "$@"' _ {}
fi

completed=$(find "$OUTPUT_ROOT/runs" -name run.json -type f | wc -l)
if [[ $STAGE == interim && $completed -eq 144 ]]; then
  mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli analyze-search \
    --root "$OUTPUT_ROOT/runs" \
    --campaign-config "$CAMPAIGN_CONFIG" \
    --output "$OUTPUT_ROOT/analysis_interim.json" \
    >"$OUTPUT_ROOT/analysis_interim.stdout.json"
  echo "R1.2 interim analysis complete: $(jq -r '.sequential_decision' "$OUTPUT_ROOT/analysis_interim.json")"
elif [[ $STAGE == full && $completed -eq 288 ]]; then
  mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.cli analyze-search \
    --root "$OUTPUT_ROOT/runs" \
    --campaign-config "$CAMPAIGN_CONFIG" \
    --output "$OUTPUT_ROOT/analysis_full.json" \
    >"$OUTPUT_ROOT/analysis_full.stdout.json"
  echo "R1.2 full analysis complete: $(jq -r '.status' "$OUTPUT_ROOT/analysis_full.json")"
else
  echo "R1.2 $STAGE session completed safely: $completed/$EXPECTED_JOBS durable lineages."
  echo "It is now safe to power off; rerun this script for the next session."
fi
