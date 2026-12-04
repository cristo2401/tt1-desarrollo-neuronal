#!/usr/bin/env bash
set -euo pipefail
phase62_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$phase62_path/../../phase5_GALAXY/galaxy_5/galaxy_5_3/run.sh" "$phase62_path/short62.py" "$@"
