#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
PHASE_ROOT="$(dirname "$(dirname "$SCRIPT_PATH")")"
REPOSITORY_ROOT="$(dirname "$PHASE_ROOT")"
CONFIG_PATH="$PHASE_ROOT/configs/rl_ecology_replication_v1.json"
SNAPSHOT_PATH="$PHASE_ROOT/configs/project_snapshot_prerun_v2.json"
EXPECTED_CONFIG_SHA256="30464528f2692e3aa9fb1faed42eb55af18d30e3bb21c220a00a0bf4b19d5fc0"
REQUIRED_ACK="ACK_RUN_RL_ECOLOGY_REPLICATION_V1"
MAMBA_EXE="${MAMBA_EXE:-mamba}"
MAMBA_ENVIRONMENT="ml-repro-pytorch"
PYTHONPATH_VALUE="$PHASE_ROOT/src:$REPOSITORY_ROOT/phase5_sol/src"

if [[ "${1:-}" == "--worker" ]]; then
    if [[ "${RL_ECOLOGY_ACK:-}" != "$REQUIRED_ACK" ]]; then
        echo "Worker refused without the campaign acknowledgement" >&2
        exit 64
    fi
    if [[ ! -f "$SNAPSHOT_PATH" ]]; then
        echo "Worker cannot verify the preregistered project snapshot" >&2
        exit 65
    fi
    if [[ "$#" -ne 6 ]]; then
        echo "worker requires config, seed, condition, inheritance and output" >&2
        exit 64
    fi
    worker_config="$2"
    worker_seed="$3"
    worker_condition="$4"
    worker_inheritance="$5"
    worker_output="$6"
    export CUDA_VISIBLE_DEVICES="${RL_ECOLOGY_CUDA_DEVICE:-0}"
    export OMP_NUM_THREADS="${RL_ECOLOGY_CPU_THREADS_PER_WORKER:-2}"
    export MKL_NUM_THREADS="$OMP_NUM_THREADS"
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    "$MAMBA_EXE" run -n "$MAMBA_ENVIRONMENT" \
        env PYTHONPATH="$PYTHONPATH_VALUE" python -m neurodev_phase5sol1.cli \
        verify-project --project-root "$PHASE_ROOT" --snapshot "$SNAPSHOT_PATH"
    "$MAMBA_EXE" run -n "$MAMBA_ENVIRONMENT" \
        env PYTHONPATH="$PYTHONPATH_VALUE" python - \
        "$worker_config" "$worker_seed" "$worker_condition" \
        "$worker_inheritance" "$worker_output" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from neurodev_phase5sol1.rl_ecology_pilot import (
    RLEcologyCondition,
    RLEcologyPilotConfig,
    RLInheritanceCondition,
    run_rl_ecology_pilot,
    write_rl_ecology_artifact,
)

config_path = Path(sys.argv[1]).resolve()
seed = int(sys.argv[2])
condition = RLEcologyCondition(sys.argv[3])
inheritance = RLInheritanceCondition(sys.argv[4])
output = Path(sys.argv[5]).resolve()
raw = config_path.read_bytes()
expected_config_sha256 = "30464528f2692e3aa9fb1faed42eb55af18d30e3bb21c220a00a0bf4b19d5fc0"
if hashlib.sha256(raw).hexdigest() != expected_config_sha256:
    raise RuntimeError("locked RL replication config hash changed")
payload = json.loads(raw)
if seed not in payload["seeds"]:
    raise ValueError("worker seed is outside the locked replication")
if condition.value not in payload["conditions"]:
    raise ValueError("worker condition is outside the locked replication")
if inheritance.value not in payload["inheritance_conditions"]:
    raise ValueError("worker inheritance is outside the locked replication")
pilot_config = RLEcologyPilotConfig(**payload["pilot_config"])
artifact = run_rl_ecology_pilot(
    seed=seed,
    condition=condition,
    inheritance_condition=inheritance,
    config=pilot_config,
)
if artifact.payload["implementation_source_sha256"] != payload["source_pins"][
    "rl_ecology_pilot_py_sha256"
]:
    raise RuntimeError("runner source differs from the locked source pin")
write_rl_ecology_artifact(output, artifact)
print(f"completed {seed} {condition.value} {inheritance.value}: {output}")
PY
    exit $?
fi

if [[ "${RL_ECOLOGY_ACK:-}" != "$REQUIRED_ACK" ]]; then
    echo "Refusing to start: export RL_ECOLOGY_ACK=$REQUIRED_ACK" >&2
    exit 64
fi
if [[ ! -x "$MAMBA_EXE" ]]; then
    echo "Mamba executable is unavailable: $MAMBA_EXE" >&2
    exit 69
fi
if [[ ! -f "$SNAPSHOT_PATH" ]]; then
    echo "Missing preregistered project snapshot: $SNAPSHOT_PATH" >&2
    exit 65
fi
actual_config_sha256="$(sha256sum "$CONFIG_PATH" | awk '{print $1}')"
if [[ "$actual_config_sha256" != "$EXPECTED_CONFIG_SHA256" ]]; then
    echo "Locked config SHA256 mismatch; refusing to run" >&2
    exit 65
fi

"$MAMBA_EXE" run -n "$MAMBA_ENVIRONMENT" \
    env PYTHONPATH="$PYTHONPATH_VALUE" python -m neurodev_phase5sol1.cli \
    verify-project --project-root "$PHASE_ROOT" --snapshot "$SNAPSHOT_PATH"

GPU_WORKERS="${RL_ECOLOGY_GPU_WORKERS:-1}"
if [[ ! "$GPU_WORKERS" =~ ^[1-9][0-9]*$ ]] || (( GPU_WORKERS > 8 )); then
    echo "RL_ECOLOGY_GPU_WORKERS must be an integer in [1, 8]" >&2
    exit 64
fi
OUTPUT_ROOT="${RL_ECOLOGY_OUTPUT_ROOT:-$PHASE_ROOT/artifacts/rl_ecology_replication_v1}"
RUN_DIRECTORY="$OUTPUT_ROOT/runs"
ANALYSIS_PATH="$OUTPUT_ROOT/analysis/summary.json"
if [[ -e "$OUTPUT_ROOT" ]]; then
    echo "Refusing to reuse or overwrite campaign root: $OUTPUT_ROOT" >&2
    exit 73
fi

seeds=(59601 59602 59603 59604 59605 59606 59607 59608)
conditions=(NO_PRIMITIVES FIXED_REGULATORY_DNA PPO_STRUCTURAL ALL_COMPATIBLE)
inheritances=(FULL RESET)

targets=()
for seed in "${seeds[@]}"; do
    for condition in "${conditions[@]}"; do
        for inheritance in "${inheritances[@]}"; do
            target="$RUN_DIRECTORY/${seed}_${condition}_${inheritance}.json"
            if [[ -e "$target" ]]; then
                echo "Refusing to overwrite existing run artifact: $target" >&2
                exit 73
            fi
            targets+=("$target")
        done
    done
done
if [[ -e "$ANALYSIS_PATH" ]]; then
    echo "Refusing to overwrite existing analysis: $ANALYSIS_PATH" >&2
    exit 73
fi
mkdir -p "$RUN_DIRECTORY"
cp -- "$CONFIG_PATH" "$OUTPUT_ROOT/locked_config.json"
cp -- "$SNAPSHOT_PATH" "$OUTPUT_ROOT/project_snapshot_prerun_v2.json"

running_pids=()
terminate_workers() {
    for pid in "${running_pids[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
}
trap terminate_workers INT TERM

wait_oldest() {
    local pid="${running_pids[0]}"
    if ! wait "$pid"; then
        echo "RL ecology worker failed; stopping remaining workers" >&2
        terminate_workers
        wait || true
        exit 1
    fi
    running_pids=("${running_pids[@]:1}")
}

target_index=0
for seed in "${seeds[@]}"; do
    for condition in "${conditions[@]}"; do
        for inheritance in "${inheritances[@]}"; do
            "$SCRIPT_PATH" --worker "$CONFIG_PATH" "$seed" "$condition" \
                "$inheritance" "${targets[$target_index]}" &
            running_pids+=("$!")
            target_index=$((target_index + 1))
            if (( ${#running_pids[@]} >= GPU_WORKERS )); then
                wait_oldest
            fi
        done
    done
done
while (( ${#running_pids[@]} > 0 )); do
    wait_oldest
done
trap - INT TERM

mkdir -p "$(dirname "$ANALYSIS_PATH")"
"$MAMBA_EXE" run -n "$MAMBA_ENVIRONMENT" \
    env PYTHONPATH="$PYTHONPATH_VALUE" python - \
    "$RUN_DIRECTORY" "$ANALYSIS_PATH" <<'PY'
from pathlib import Path
import sys

from neurodev_phase5sol1.rl_ecology_analysis import (
    analyze_locked_rl_ecology_directory,
    write_rl_ecology_analysis,
)

analysis = analyze_locked_rl_ecology_directory(Path(sys.argv[1]))
write_rl_ecology_analysis(Path(sys.argv[2]), analysis)
print(f"analysis completed: {sys.argv[2]}")
PY

"$MAMBA_EXE" run -n "$MAMBA_ENVIRONMENT" \
    env PYTHONPATH="$PYTHONPATH_VALUE" python -m neurodev_phase5sol1.cli \
    verify-project --project-root "$PHASE_ROOT" \
    --snapshot "$OUTPUT_ROOT/project_snapshot_prerun_v2.json"

echo "RL ecology replication finished without overwrites: $OUTPUT_ROOT"
