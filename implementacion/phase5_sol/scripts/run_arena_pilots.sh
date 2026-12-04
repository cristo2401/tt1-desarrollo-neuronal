#!/usr/bin/env bash
set -euo pipefail

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_root="${PHASE5SOL_OUTPUT_ROOT:-${phase_root}/artifacts/v12_operational_rerun}"
max_workers="${PHASE5SOL_MAX_WORKERS:-12}"
acknowledgement="${PHASE5SOL_ACKNOWLEDGE:-}"

if [[ "${acknowledgement}" != "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY" ]]; then
  echo "REFUSED: Phase 5-SOL V12 results were already observed and are discovery-only." >&2
  echo "Set PHASE5SOL_ACKNOWLEDGE=RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY to continue." >&2
  exit 64
fi
if [[ ! "${max_workers}" =~ ^[1-9][0-9]*$ ]] || (( max_workers > 12 )); then
  echo "PHASE5SOL_MAX_WORKERS must be an integer from 1 through 12." >&2
  exit 64
fi
if [[ -e "${output_root}" ]] && find "${output_root}" -mindepth 1 -print -quit | grep -q .; then
  echo "REFUSED: output root is not empty; existing artifacts will never be overwritten:" >&2
  echo "${output_root}" >&2
  exit 73
fi

mkdir -p "${output_root}/runs" "${output_root}/logs" "${output_root}/analysis"
exec > >(tee "${output_root}/driver.log") 2>&1

echo "=== V12 RETROSPECTIVE TECHNICAL DISCOVERY — NOT CONFIRMATORY ==="
echo "Seeds: 50901..50906; conditions: SOL_FULL_T2, SOL_T1, SOL_NO_PATTERN_SHAM"
echo "Protocol: 240 steps, batch 64; max workers: ${max_workers}; device: cuda"
echo "External downloads/tests are disabled. Output: ${output_root}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_cli() {
  mamba run -n ml-repro-pytorch env \
    PYTHONPATH="${phase_root}/src" \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python -m neurodev_phase5sol.cli "$@"
}

run_cli snapshot-source \
  --root "${phase_root}" \
  --output "${output_root}/source_snapshot.json" \
  >"${output_root}/logs/snapshot-source.log" 2>&1
run_cli audit-arena \
  --output "${output_root}/arena_audit.json" \
  >"${output_root}/logs/audit-arena.log" 2>&1
run_cli match-arena-resources \
  --config "${phase_root}/configs/resource_grid_v12_r2.json" \
  --batch-size 64 --seed 50991 \
  --output "${output_root}/resource_match.json" \
  >"${output_root}/logs/resource-match.log" 2>&1

pids=()
labels=()
failed=0

reap_first() {
  local pid="${pids[0]}"
  local label="${labels[0]}"
  if ! wait "${pid}"; then
    echo "FAILED: ${label}; inspect ${output_root}/logs/${label}.log" >&2
    failed=1
  else
    echo "COMPLETE: ${label}"
  fi
  pids=("${pids[@]:1}")
  labels=("${labels[@]:1}")
}

launch_pilot() {
  local seed="$1"
  local condition="$2"
  local label="${seed}_${condition}"
  (
    run_cli pilot-arena \
      --seeds "${seed}" \
      --conditions "${condition}" \
      --output-root "${output_root}/runs" \
      --device cuda --steps 240 --batch-size 64
  ) >"${output_root}/logs/${label}.log" 2>&1 &
  pids+=("$!")
  labels+=("${label}")
  if (( ${#pids[@]} >= max_workers )); then
    reap_first
  fi
}

for seed in 50901 50902 50903 50904 50905 50906; do
  for condition in SOL_FULL_T2 SOL_T1 SOL_NO_PATTERN_SHAM; do
    launch_pilot "${seed}" "${condition}"
  done
done
while (( ${#pids[@]} )); do
  reap_first
done
if (( failed )); then
  echo "One or more V12 discovery runs failed; summaries were not generated." >&2
  exit 1
fi

run_cli summarize-pilots \
  --root "${output_root}/runs" \
  --output "${output_root}/analysis/algebra_summary.json" \
  >"${output_root}/logs/summarize-pilots.log" 2>&1
run_cli analyze-discovery \
  --root "${output_root}/runs" \
  --output "${output_root}/analysis/discovery_analysis.json" \
  --bootstrap-resamples 10000 --bootstrap-seed 5900731 \
  >"${output_root}/logs/analyze-discovery.log" 2>&1
mamba run -n ml-repro-pytorch env PYTHONPATH="${phase_root}/src" \
  python "${phase_root}/scripts/verify_v12_rerun.py" \
  --canonical-root "${phase_root}/artifacts/canonical_v12/algebra/runs" \
  --rerun-root "${output_root}/runs" \
  --output "${output_root}/analysis/v12_reproducibility.json" \
  >"${output_root}/logs/verify-v12-rerun.log" 2>&1

echo "V12 retrospective discovery rerun complete and byte/payload verification passed."
echo "Analysis: ${output_root}/analysis"
