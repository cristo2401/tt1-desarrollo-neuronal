#!/usr/bin/env bash
set -euo pipefail
stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$stage:${PYTHONPATH:-}"
if [[ "${1:-}" == test ]]; then
    shift
    exec "$stage/../phase8_4/run.sh" python -m pytest -q --disable-warnings -p no:cacheprovider "$stage/test85.py" "$@"
fi
exec "$stage/../phase8_4/run.sh" python "$stage/campana85.py" "$@"
