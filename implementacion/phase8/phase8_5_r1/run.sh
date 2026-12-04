#!/usr/bin/env bash
set -euo pipefail
stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$stage/../phase8_4/run.sh" python "$stage/arranque.py" "$@"
