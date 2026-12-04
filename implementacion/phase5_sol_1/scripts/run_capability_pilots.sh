#!/usr/bin/env bash
set -euo pipefail

required_ack="RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
if [[ "${PHASE5SOL1_ACKNOWLEDGE:-}" != "${required_ack}" ]]; then
  echo "Refusing to run: set PHASE5SOL1_ACKNOWLEDGE=${required_ack}" >&2
  exit 64
fi

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
manifest="${phase_root}/configs/capability_expected_design_v1.json"
snapshot="${phase_root}/configs/project_snapshot_prerun_v2.json"
campaign_root="${PHASE5SOL1_OUTPUT_ROOT:-${phase_root}/artifacts/capability_discovery_v1}"
run_root="${campaign_root}/runs"
maximum_workers="${PHASE5SOL1_MAX_WORKERS:-4}"
device="cuda"

if ! [[ "${maximum_workers}" =~ ^[1-9][0-9]*$ ]] || (( maximum_workers > 12 )); then
  echo "PHASE5SOL1_MAX_WORKERS must be an integer in [1, 12]" >&2
  exit 64
fi
if [[ -e "${campaign_root}" ]]; then
  echo "Refusing to reuse or overwrite campaign root: ${campaign_root}" >&2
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
pilot_python="$(mamba run -n ml-repro-pytorch which python | tail -n 1)"

"${pilot_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${snapshot}"

readarray -t locked_values < <(
  "${pilot_python}" - "${manifest}" "${phase_root}" <<'PY'
import json
import sys
from pathlib import Path

from neurodev_phase5sol1.analysis import load_expected_design_manifest
from neurodev_phase5sol1.runners import (
    CapabilityPilotConfig,
    _json_config_sha256,
    _source_tree_sha256,
)

manifest_path = Path(sys.argv[1])
phase_root = Path(sys.argv[2])
manifest = load_expected_design_manifest(manifest_path)
if manifest.donors != (0,):
    raise SystemExit("capability pilot must use the single synthetic donor 0")
if manifest.config_sha256 is None or manifest.source_sha256 is None:
    raise SystemExit("capability manifest is not frozen to config/source hashes")
if _json_config_sha256(CapabilityPilotConfig()) != manifest.config_sha256:
    raise SystemExit("runtime capability config differs from the frozen manifest")
if _source_tree_sha256(phase_root) != manifest.source_sha256:
    raise SystemExit("runtime source tree differs from the frozen capability manifest")
print(" ".join(str(value) for value in manifest.child_seeds))
print(" ".join(manifest.controllers))
print(" ".join(manifest.conditions))
print(len(manifest.child_seeds) * len(manifest.controllers) * len(manifest.conditions))
PY
)
seeds="${locked_values[0]}"
controllers="${locked_values[1]}"
recoveries="${locked_values[2]}"
expected_runs="${locked_values[3]}"

mkdir -p "${run_root}" "${campaign_root}/logs"
cp -- "${manifest}" "${campaign_root}/locked_manifest.json"
cp -- "${snapshot}" "${campaign_root}/project_snapshot_prerun_v2.json"

run_one() {
  local seed="$1"
  local controller="$2"
  local recovery="$3"
  local label="seed_${seed}__${recovery}__${controller}"
  "${pilot_python}" -m neurodev_phase5sol1.cli \
    run-capability-pilot \
    --seed "${seed}" \
    --controller "${controller}" \
    --recovery "${recovery}" \
    --device "${device}" \
    --output-root "${run_root}" \
    --acknowledge "${required_ack}" \
    >"${campaign_root}/logs/${label}.log" 2>&1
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
    echo "Capability worker failed; terminating remaining workers" >&2
    terminate_workers
    wait || true
    exit 1
  fi
  running_pids=("${running_pids[@]:1}")
}

for seed in ${seeds}; do
  for recovery in ${recoveries}; do
    for controller in ${controllers}; do
      run_one "${seed}" "${controller}" "${recovery}" &
      running_pids+=("$!")
      if (( ${#running_pids[@]} >= maximum_workers )); then
        wait_oldest
      fi
    done
  done
done
while (( ${#running_pids[@]} > 0 )); do
  wait_oldest
done
trap - INT TERM EXIT

actual_runs="$(find "${run_root}" -maxdepth 1 -type f -name 'seed_*__*.json' | wc -l)"
if [[ "${actual_runs}" != "${expected_runs}" ]]; then
  echo "Expected ${expected_runs} capability runs, found ${actual_runs}" >&2
  exit 66
fi

"${pilot_python}" -m neurodev_phase5sol1.cli analyze-discovery \
  --artifacts-root "${run_root}" \
  --output "${campaign_root}/analysis.json" \
  --bootstrap-seed 59101 \
  --bootstrap-replicates 10000 \
  --expected-manifest "${manifest}"

"${pilot_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${campaign_root}/project_snapshot_prerun_v2.json"
