#!/usr/bin/env bash
set -euo pipefail
phase60_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
phase53_dir="$phase60_dir/../../phase5_GALAXY/galaxy_5/galaxy_5_3"
bash "$phase60_dir/run.sh" verify
export CUDA_VISIBLE_DEVICES=""
exec bash "$phase53_dir/run.sh" "$phase60_dir/audit60.py"
