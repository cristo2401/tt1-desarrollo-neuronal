#!/usr/bin/env bash
set -euo pipefail

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_root="${PHASE5SOL_OUTPUT_ROOT:-${phase_root}/artifacts/resource_controls_v12_r2}"
max_workers="${PHASE5SOL_MAX_WORKERS:-12}"
acknowledgement="${PHASE5SOL_ACKNOWLEDGE:-}"

if [[ "${acknowledgement}" != "RETROSPECTIVE_POSTHOC_NON_CONFIRMATORY" ]]; then
  echo "REFUSED: R2 was created after V12 results were observed." >&2
  echo "These controls are retrospective, contaminated discovery and cannot be confirmatory." >&2
  echo "Set PHASE5SOL_ACKNOWLEDGE=RETROSPECTIVE_POSTHOC_NON_CONFIRMATORY to continue." >&2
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

mkdir -p \
  "${output_root}/sol/runs" \
  "${output_root}/static/runs" \
  "${output_root}/logs" \
  "${output_root}/analysis"
exec > >(tee "${output_root}/driver.log") 2>&1

echo "=== V12 R2 RETROSPECTIVE POST-HOC RESOURCE CONTROLS — NOT CONFIRMATORY ==="
echo "Seeds: 50901..50906; SOL_FULL_T2 + STATIC_PARAM_MATCHED + STATIC_COMPUTE_MATCHED"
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

launch_sol() {
  local seed="$1"
  local label="sol_${seed}_SOL_FULL_T2"
  (
    run_cli pilot-arena \
      --seeds "${seed}" --conditions SOL_FULL_T2 \
      --output-root "${output_root}/sol/runs" \
      --device cuda --steps 240 --batch-size 64
  ) >"${output_root}/logs/${label}.log" 2>&1 &
  pids+=("$!")
  labels+=("${label}")
  if (( ${#pids[@]} >= max_workers )); then
    reap_first
  fi
}

launch_static() {
  local seed="$1"
  local condition="$2"
  local label="static_${seed}_${condition}"
  (
    run_cli pilot-static-arena \
      --seeds "${seed}" --conditions "${condition}" \
      --output-root "${output_root}/static/runs" \
      --device cuda
  ) >"${output_root}/logs/${label}.log" 2>&1 &
  pids+=("$!")
  labels+=("${label}")
  if (( ${#pids[@]} >= max_workers )); then
    reap_first
  fi
}

for seed in 50901 50902 50903 50904 50905 50906; do
  launch_sol "${seed}"
  launch_static "${seed}" STATIC_PARAM_MATCHED
  launch_static "${seed}" STATIC_COMPUTE_MATCHED
done
while (( ${#pids[@]} )); do
  reap_first
done
if (( failed )); then
  echo "One or more resource-control runs failed; summaries were not generated." >&2
  exit 1
fi

run_cli summarize-pilots \
  --root "${output_root}/sol/runs" \
  --output "${output_root}/analysis/sol_summary.json" \
  >"${output_root}/logs/summarize-sol.log" 2>&1
mamba run -n ml-repro-pytorch env PYTHONPATH="${phase_root}/src" \
  python -c \
  'import sys; from pathlib import Path; from neurodev_phase5sol.pilot_static import summarize_static_arena_pilots; summarize_static_arena_pilots(Path(sys.argv[1]), Path(sys.argv[2]))' \
  "${output_root}/static/runs" \
  "${output_root}/analysis/static_summary.json" \
  >"${output_root}/logs/summarize-static.log" 2>&1
run_cli analyze-resource-controls \
  --sol-root "${output_root}/sol/runs" \
  --static-root "${output_root}/static/runs" \
  --output "${output_root}/analysis/paired_analysis.json" \
  --bootstrap-resamples 10000 --bootstrap-seed 5900731 \
  >"${output_root}/logs/analyze-resource-controls.log" 2>&1
mamba run -n ml-repro-pytorch env PYTHONPATH="${phase_root}/src" \
  python "${phase_root}/scripts/verify_v12_rerun.py" \
  --canonical-root "${phase_root}/artifacts/canonical_v12/algebra/runs" \
  --rerun-root "${output_root}/sol/runs" \
  --output "${output_root}/analysis/sol_v12_reproducibility.json" \
  >"${output_root}/logs/verify-sol-rerun.log" 2>&1

echo "Retrospective V12 resource controls complete. No confirmatory claim is permitted."
echo "Summaries and reproducibility audit: ${output_root}/analysis"
