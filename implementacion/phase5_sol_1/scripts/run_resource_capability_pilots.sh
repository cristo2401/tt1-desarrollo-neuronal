#!/usr/bin/env bash
set -euo pipefail

if [[ "${PHASE5SOL1_ACKNOWLEDGE:-}" != "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY" ]]; then
  echo "Refusing to run: set PHASE5SOL1_ACKNOWLEDGE=RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY" >&2
  exit 64
fi

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
locked_config="${phase_root}/configs/resource_capability_replication_v1.json"
snapshot="${phase_root}/configs/project_snapshot_prerun_v1.json"
output_root="${PHASE5SOL1_RESOURCE_OUTPUT_ROOT:-${phase_root}/artifacts/resource_capability_replication_v1}"
maximum_workers="${PHASE5SOL1_RESOURCE_MAX_WORKERS:-2}"
seeds="59701 59702 59703 59704 59705 59706"

if ! [[ "${maximum_workers}" =~ ^[1-9][0-9]*$ ]] || (( maximum_workers > 6 )); then
  echo "PHASE5SOL1_RESOURCE_MAX_WORKERS must be an integer in [1, 6]" >&2
  exit 64
fi
if [[ -e "${output_root}" ]]; then
  echo "Refusing to overwrite or reuse campaign root: ${output_root}" >&2
  exit 66
fi
if [[ ! -f "${locked_config}" ]]; then
  echo "Missing locked resource-capability config: ${locked_config}" >&2
  exit 65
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
resource_python="$(mamba run -n ml-repro-pytorch which python | tail -n 1)"
"${resource_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${snapshot}"
mkdir -p "${output_root}" "${output_root}/logs"
cp -- "${locked_config}" "${output_root}/locked_config.json"
cp -- "${snapshot}" "${output_root}/project_snapshot_prerun_v1.json"
source_before="$(find "${phase_root}/src/neurodev_phase5sol1" -maxdepth 1 -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"

run_seed() {
  local seed="$1"
  "${resource_python}" -m neurodev_phase5sol1.resource_capability_pilot \
    --config "${locked_config}" \
    --seed "${seed}" \
    --output "${output_root}/seed_${seed}.json" \
    --acknowledge RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY \
    >"${output_root}/logs/seed_${seed}.log" 2>&1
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
    echo "Resource-capability worker failed; terminating remaining workers" >&2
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
  echo "Source tree changed while resource-capability pilots were running" >&2
  exit 65
fi
"${resource_python}" -m neurodev_phase5sol1.resource_capability_analysis \
  --config "${locked_config}" \
  --artifacts-root "${output_root}" \
  --output "${output_root}/analysis.json" \
  --bootstrap-replicates 10000 \
  --bootstrap-seed 59701001
"${resource_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${output_root}/project_snapshot_prerun_v1.json"
