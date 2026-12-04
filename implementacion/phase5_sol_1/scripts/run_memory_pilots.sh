#!/usr/bin/env bash
set -euo pipefail

required_acknowledgement="RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
if [[ "${PHASE5SOL1_ACKNOWLEDGE:-}" != "${required_acknowledgement}" ]]; then
  echo "Refusing to run: set PHASE5SOL1_ACKNOWLEDGE=${required_acknowledgement}" >&2
  exit 64
fi

for forbidden_override in \
  PHASE5SOL1_MEMORY_SEEDS \
  PHASE5SOL1_DEVICE \
  PHASE5SOL1_MAX_WORKERS; do
  if [[ -n "${!forbidden_override:-}" ]]; then
    echo "Refusing scientific override: ${forbidden_override} is locked by the manifest" >&2
    exit 64
  fi
done

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
locked_config="${phase_root}/configs/memory_replication_v1.json"
campaign_root="${PHASE5SOL1_MEMORY_CAMPAIGN_ROOT:-${phase_root}/artifacts/memory_replication_v1}"
output_root="${campaign_root}/runs"
analysis_output="${campaign_root}/analysis.json"

if [[ -e "${campaign_root}" ]]; then
  echo "Refusing to reuse or overwrite memory campaign root: ${campaign_root}" >&2
  exit 66
fi

export PYTHONPATH="${phase_root}/src:${phase_root}/../phase5_sol/src:${phase_root}/../phase5_89/src:${phase_root}/../phase5/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# The environment name itself is validated against the locked manifest below.
bootstrap_environment="ml-repro-pytorch"
pilot_python="$(mamba run -n "${bootstrap_environment}" which python | tail -n 1)"
locked_output="$(${pilot_python} - "${locked_config}" "${phase_root}" <<'PY'
from pathlib import Path
import sys

from neurodev_phase5sol1.memory_analysis import load_locked_memory_design

design = load_locked_memory_design(
    Path(sys.argv[1]),
    project_root=Path(sys.argv[2]),
    verify_snapshot=True,
)
if design.snapshot_tree_sha256 is None:
    raise RuntimeError("locked memory snapshot was not verified")
print(" ".join(str(seed) for seed in design.seeds))
print(" ".join(condition.value for condition in design.conditions))
print(design.parallel_workers)
print(design.device)
print(design.mamba_environment)
print(design.snapshot_path)
print(design.bootstrap_replicates)
print(design.bootstrap_seed)
print(len(design.seeds) * len(design.conditions))
print(design.manifest_payload_sha256)
print(design.snapshot_tree_sha256)
PY
)" || {
  echo "Locked memory manifest/project snapshot preflight failed" >&2
  exit 65
}
mapfile -t locked_values <<<"${locked_output}"
if (( ${#locked_values[@]} != 11 )); then
  echo "Locked memory preflight returned an invalid contract" >&2
  exit 65
fi

seeds="${locked_values[0]}"
conditions="${locked_values[1]}"
maximum_workers="${locked_values[2]}"
device="${locked_values[3]}"
mamba_environment="${locked_values[4]}"
snapshot_path="${locked_values[5]}"
bootstrap_replicates="${locked_values[6]}"
bootstrap_seed="${locked_values[7]}"
expected_runs="${locked_values[8]}"
manifest_payload_sha256="${locked_values[9]}"
snapshot_tree_sha256="${locked_values[10]}"

if [[ "${mamba_environment}" != "${bootstrap_environment}" ]]; then
  echo "Locked memory environment differs from the preflight environment" >&2
  exit 65
fi
if ! [[ "${maximum_workers}" =~ ^[1-9][0-9]*$ ]] || (( maximum_workers > 12 )); then
  echo "Locked parallel_workers must be an integer in [1, 12]" >&2
  exit 65
fi

mkdir -p "${output_root}" "${campaign_root}/logs"
cp -- "${locked_config}" "${campaign_root}/locked_manifest.json"
cp -- "${snapshot_path}" "${campaign_root}/project_snapshot_prerun.json"
printf '%s\n' "${manifest_payload_sha256}" >"${campaign_root}/manifest_payload_sha256.txt"
printf '%s\n' "${snapshot_tree_sha256}" >"${campaign_root}/project_snapshot_tree_sha256.txt"

run_one() {
  local seed="$1"
  local condition="$2"
  local label="seed_${seed}__${condition}"
  "${pilot_python}" -m neurodev_phase5sol1.cli \
    run-memory-pilot \
    --seed "${seed}" \
    --condition "${condition}" \
    --device "${device}" \
    --output-root "${output_root}" \
    --acknowledge "${required_acknowledgement}" \
    >"${campaign_root}/logs/${label}.log" 2>&1
}

running_pids=()
terminate_workers() {
  local pid
  for pid in "${running_pids[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
}
trap terminate_workers EXIT
trap 'exit 130' INT TERM

wait_oldest() {
  local pid="${running_pids[0]}"
  if ! wait "${pid}"; then
    echo "Memory worker failed; terminating the remaining workers" >&2
    terminate_workers
    wait || true
    exit 1
  fi
  running_pids=("${running_pids[@]:1}")
}

for seed in ${seeds}; do
  for condition in ${conditions}; do
    run_one "${seed}" "${condition}" &
    running_pids+=("$!")
    if (( ${#running_pids[@]} >= maximum_workers )); then
      wait_oldest
    fi
  done
done
while (( ${#running_pids[@]} > 0 )); do
  wait_oldest
done
trap - EXIT INT TERM

actual_runs="$(find "${output_root}" -maxdepth 1 -type f -name 'seed_*__*.json' | wc -l)"
if [[ "${actual_runs}" != "${expected_runs}" ]]; then
  echo "Expected ${expected_runs} immutable memory artifacts, found ${actual_runs}" >&2
  exit 67
fi

# Reloading with verify_snapshot=True is the post-campaign whole-project check.
"${pilot_python}" - "${locked_config}" "${phase_root}" "${output_root}" "${analysis_output}" <<'PY'
from pathlib import Path
import sys

from neurodev_phase5sol1.memory_analysis import (
    analyze_memory_pilots,
    load_locked_memory_design,
)

design = load_locked_memory_design(
    Path(sys.argv[1]),
    project_root=Path(sys.argv[2]),
    verify_snapshot=True,
)
payload = analyze_memory_pilots(
    Path(sys.argv[3]),
    output_path=Path(sys.argv[4]),
    bootstrap_replicates=design.bootstrap_replicates,
    bootstrap_seed=design.bootstrap_seed,
    locked_design=design,
)
expected = len(design.seeds) * len(design.conditions)
if payload["observed_runs"] != expected or payload["expected_runs"] != expected:
    raise RuntimeError("locked memory analysis did not consume the complete grid")
PY

"${pilot_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${campaign_root}/project_snapshot_prerun.json"

echo "Memory replication completed without overwrite: ${campaign_root}"
