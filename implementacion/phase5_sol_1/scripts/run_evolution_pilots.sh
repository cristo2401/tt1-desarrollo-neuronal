#!/usr/bin/env bash
set -euo pipefail

required_acknowledgement="RETROSPECTIVE_EVOLUTION_PILOT_NOT_CONFIRMATORY"
if [[ "${PHASE5SOL1_EVOLUTION_ACKNOWLEDGE:-}" != "${required_acknowledgement}" ]]; then
  echo "Refusing to run: set PHASE5SOL1_EVOLUTION_ACKNOWLEDGE=${required_acknowledgement}" >&2
  exit 64
fi

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
manifest="${phase_root}/configs/evolution_replication_v1.json"
snapshot="${phase_root}/configs/project_snapshot_prerun_v2.json"
campaign_root="${PHASE5SOL1_EVOLUTION_OUTPUT_ROOT:-${phase_root}/artifacts/evolution_replication_v1}"
run_root="${campaign_root}/runs"

if [[ -e "${campaign_root}" ]]; then
  echo "Refusing to reuse or overwrite campaign root: ${campaign_root}" >&2
  exit 65
fi
if [[ ! -f "${snapshot}" ]]; then
  echo "Missing preregistered project snapshot: ${snapshot}" >&2
  exit 65
fi

export PYTHONPATH="${phase_root}/src:${phase_root}/../phase5_sol/src"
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
import hashlib
import json
import sys
from pathlib import Path

from neurodev_phase5sol1.evolution_pilot import EvolutionPilotConfig, _source_sha256

manifest_path = Path(sys.argv[1])
phase_root = Path(sys.argv[2])
payload = json.loads(manifest_path.read_text(encoding="utf-8"))
stored = payload.pop("manifest_payload_sha256")
actual = hashlib.sha256(
    json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
).hexdigest()
if stored != actual:
    raise SystemExit("locked evolution manifest hash mismatch")
if payload["status"] != "LOCKED_NOT_RUN" or payload["campaign_execution"]["status"] != "NOT_RUN":
    raise SystemExit("evolution campaign manifest is not in the locked NOT_RUN state")
config = EvolutionPilotConfig.canonical().to_dict()
config_hash = hashlib.sha256(
    json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
).hexdigest()
if config != payload["pilot_config"] or config_hash != payload["pilot_config_sha256"]:
    raise SystemExit("runtime canonical config differs from the locked manifest")
source_hash = _source_sha256(phase_root)
if source_hash != payload["pilot_source_sha256"]:
    raise SystemExit("runtime pilot source differs from the locked manifest")
analysis_path = phase_root / "src" / "neurodev_phase5sol1" / "evolution_analysis.py"
analysis_hash = hashlib.sha256(analysis_path.read_bytes()).hexdigest()
if analysis_hash != payload["analysis_source_sha256"]:
    raise SystemExit("runtime analysis source differs from the locked manifest")
print(" ".join(str(seed) for seed in payload["seeds"]))
print(" ".join(payload["conditions"]))
print(payload["expected_runs"])
print(payload["analysis"]["bootstrap_samples"])
print(payload["analysis"]["bootstrap_seed"])
print(payload["resources"]["parallel_workers"])
print(payload["resources"]["device"])
PY
)
seeds="${locked_values[0]}"
conditions="${locked_values[1]}"
expected_runs="${locked_values[2]}"
bootstrap_samples="${locked_values[3]}"
bootstrap_seed="${locked_values[4]}"
maximum_workers="${locked_values[5]}"
device="${locked_values[6]}"

if ! [[ "${maximum_workers}" =~ ^[1-9][0-9]*$ ]] || (( maximum_workers > 12 )); then
  echo "Locked parallel_workers must be an integer in [1, 12]" >&2
  exit 64
fi

mkdir -p "${run_root}" "${campaign_root}/logs"
cp -- "${manifest}" "${campaign_root}/locked_manifest.json"
cp -- "${snapshot}" "${campaign_root}/project_snapshot_prerun_v2.json"

run_one() {
  local seed="$1"
  local condition="$2"
  local label="seed_${seed}__${condition}"
  "${pilot_python}" -c '
import sys
from pathlib import Path
from neurodev_phase5sol1.evolution_pilot import (
    EvolutionCondition,
    EvolutionPilotConfig,
    write_evolution_pilot,
)
write_evolution_pilot(
    Path(sys.argv[1]),
    seed=int(sys.argv[2]),
    condition=EvolutionCondition(sys.argv[3]),
    device=sys.argv[4],
    config=EvolutionPilotConfig.canonical(),
)
' "${run_root}" "${seed}" "${condition}" "${device}" \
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
    echo "Evolution worker failed; terminating remaining workers" >&2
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
trap - INT TERM EXIT

actual_runs="$(find "${run_root}" -maxdepth 1 -type f -name 'seed_*__*.json' | wc -l)"
if [[ "${actual_runs}" != "${expected_runs}" ]]; then
  echo "Expected ${expected_runs} immutable run artifacts, found ${actual_runs}" >&2
  exit 66
fi

"${pilot_python}" -c '
import sys
from pathlib import Path
from neurodev_phase5sol1.evolution_analysis import write_evolution_analysis
root = Path(sys.argv[1])
seeds = tuple(int(value) for value in sys.argv[3].split())
write_evolution_analysis(
    Path(sys.argv[2]),
    sorted(root.glob("seed_*__*.json")),
    expected_seeds=seeds,
    bootstrap_samples=int(sys.argv[4]),
    bootstrap_seed=int(sys.argv[5]),
)
' "${run_root}" "${campaign_root}/analysis.json" "${seeds}" \
  "${bootstrap_samples}" "${bootstrap_seed}"

"${pilot_python}" - "${manifest}" "${phase_root}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from neurodev_phase5sol1.evolution_pilot import _source_sha256

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
phase_root = Path(sys.argv[2])
if _source_sha256(phase_root) != payload["pilot_source_sha256"]:
    raise SystemExit("pilot source changed during evolution campaign")
analysis_path = phase_root / "src" / "neurodev_phase5sol1" / "evolution_analysis.py"
if hashlib.sha256(analysis_path.read_bytes()).hexdigest() != payload["analysis_source_sha256"]:
    raise SystemExit("analysis source changed during evolution campaign")
PY

"${pilot_python}" -m neurodev_phase5sol1.cli verify-project \
  --project-root "${phase_root}" \
  --snapshot "${campaign_root}/project_snapshot_prerun_v2.json"
