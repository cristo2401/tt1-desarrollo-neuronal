#!/usr/bin/env bash
set -euo pipefail
phase64_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$phase64_dir/../../phase5_GALAXY/galaxy_5/galaxy_5_3/run.sh" "$phase64_dir/review_formats64.py" "$@"
