#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
environment_name="ml-repro-pytorch"
shard_count=8
export PYTHONPATH="$project_dir/src:$project_dir/../phase1/src:$project_dir/../phase2/src:$project_dir/../phase3/src:$project_dir/../phase3_5/src:$project_dir/../phase4/src:$project_dir/../phase4_5/src:$project_dir/../phase4_6/src${PYTHONPATH:+:$PYTHONPATH}"

mamba run -n "$environment_name" python -m pip install -e "$project_dir" --no-deps
mamba run -n "$environment_name" python -m neurodev_phase47.cli preregister --project "$project_dir"
mamba run -n "$environment_name" python -m neurodev_phase47.cli pilot --project "$project_dir"
mamba run -n "$environment_name" python -m neurodev_phase47.cli discover --project "$project_dir"

mkdir -p "$project_dir/artifacts/canonical/shards"
pids=()
for shard_index in $(seq 0 $((shard_count - 1))); do
  mamba run -n "$environment_name" python -m neurodev_phase47.cli evaluate \
    --project "$project_dir" --shard-index "$shard_index" --shard-count "$shard_count" \
    >"$project_dir/artifacts/canonical/shards/worker_${shard_index}.log" 2>&1 &
  pids+=("$!")
done
for process_id in "${pids[@]}"; do
  wait "$process_id"
done

mamba run -n "$environment_name" python -m neurodev_phase47.cli merge \
  --project "$project_dir" --shard-count "$shard_count"
mamba run -n "$environment_name" python -m neurodev_phase47.cli prune --project "$project_dir"
mamba run -n "$environment_name" python -m neurodev_phase47.cli analyze --project "$project_dir"
mamba run -n "$environment_name" python -m neurodev_phase47.cli finalize --project "$project_dir"

