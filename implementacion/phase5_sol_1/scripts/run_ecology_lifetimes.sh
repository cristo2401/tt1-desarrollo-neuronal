#!/usr/bin/env bash
set -euo pipefail

if [[ "${PHASE5SOL1_ACKNOWLEDGE:-}" != "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY" ]]; then
  echo "Refusing to run: set PHASE5SOL1_ACKNOWLEDGE=RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY" >&2
  exit 64
fi

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
locked_config="${phase_root}/configs/ecology_lifetimes_replication_v1.json"
snapshot="${phase_root}/configs/project_snapshot_prerun_v2.json"
campaign_root="${PHASE5SOL1_ECOLOGY_OUTPUT_ROOT:-${phase_root}/artifacts/ecology_lifetimes_replication_v1}"
output_root="${campaign_root}/runs"
analysis_output="${campaign_root}/analysis.json"
maximum_workers="${PHASE5SOL1_ECOLOGY_MAX_WORKERS:-2}"
seeds="59501 59502 59503 59504 59505 59506"

if ! [[ "${maximum_workers}" =~ ^[1-9][0-9]*$ ]] || (( maximum_workers > 6 )); then
  echo "PHASE5SOL1_ECOLOGY_MAX_WORKERS must be an integer in [1, 6]" >&2
  exit 64
fi

if [[ -e "${campaign_root}" ]]; then
  echo "Refusing to overwrite or reuse ecology campaign root: ${campaign_root}" >&2
  exit 66
fi
if [[ ! -f "${snapshot}" ]]; then
  echo "Missing preregistered project snapshot: ${snapshot}" >&2
  exit 65
fi

export PYTHONPATH="${phase_root}/src:${phase_root}/../phase5_sol/src:${phase_root}/../phase5_89/src:${phase_root}/../phase5/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ecology_python="$(mamba run -n ml-repro-pytorch which python | tail -n 1)"
"${ecology_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${snapshot}"
mkdir -p "${output_root}" "${campaign_root}/logs"
cp -- "${locked_config}" "${campaign_root}/locked_config.json"
cp -- "${snapshot}" "${campaign_root}/project_snapshot_prerun_v2.json"
source_before="$(find "${phase_root}/src/neurodev_phase5sol1" -maxdepth 1 -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"

run_seed() {
  local seed="$1"
  "${ecology_python}" -m neurodev_phase5sol1.ecology_analysis \
    run-locked-seed \
    --config "${locked_config}" \
    --seed "${seed}" \
    --output-root "${output_root}" \
    --source-sha256 "${source_before}" \
    --acknowledge RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY \
    >"${campaign_root}/logs/seed_${seed}.log" 2>&1
}

running_pids=()
terminate_workers() {
  for pid in "${running_pids[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
}
trap terminate_workers INT TERM EXIT

wait_oldest() {
  local pid="${running_pids[0]}"
  if ! wait "${pid}"; then
    echo "Ecology worker failed; terminating remaining workers" >&2
    terminate_workers
    wait || true
    exit 1
  fi
  running_pids=("${running_pids[@]:1}")
}

for seed in ${seeds}; do
  run_seed "${seed}" &
  running_pids+=("$!")
  if (( ${#running_pids[@]} >= maximum_workers )); then
    wait_oldest
  fi
done
while (( ${#running_pids[@]} > 0 )); do
  wait_oldest
done
trap - INT TERM EXIT

source_after="$(find "${phase_root}/src/neurodev_phase5sol1" -maxdepth 1 -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
if [[ "${source_before}" != "${source_after}" ]]; then
  echo "Source tree changed while ecology lifetimes were running" >&2
  exit 65
fi

"${ecology_python}" -m neurodev_phase5sol1.ecology_analysis \
  analyze \
  --config "${locked_config}" \
  --artifacts-root "${output_root}" \
  --output "${analysis_output}"

"${ecology_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${campaign_root}/project_snapshot_prerun_v2.json"
