#!/usr/bin/env bash
set -euo pipefail
phase63_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$phase63_root/../../phase5_GALAXY/galaxy_5/galaxy_5_3/run.sh" "$phase63_root/run63.py" "$@"
