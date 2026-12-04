#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
R2_WHEEL=$(find "$PROJECT_ROOT/vendor/r2_core" -maxdepth 1 -name '*.whl' -print -quit)
RUNTIME_PREFIX=$(mamba run -n ml-repro-pytorch python -c 'import sys; print(sys.prefix)')
FORBIDDEN="$PROJECT_ROOT/../galaxy_1_sealed"

if [[ -z "$R2_WHEEL" || ! -f "$R2_WHEEL" ]]; then
  echo "R2 core wheel is missing" >&2
  exit 65
fi
if ! command -v bwrap >/dev/null 2>&1; then
  echo "bubblewrap is required for the canonical search worker" >&2
  exit 69
fi

bwrap \
  --unshare-all \
  --new-session \
  --die-with-parent \
  --cap-drop ALL \
  --proc /proc \
  --dev /dev \
  --tmpfs /tmp \
  --ro-bind /usr /usr \
  --ro-bind /lib /lib \
  --ro-bind /lib64 /lib64 \
  --ro-bind "$RUNTIME_PREFIX" "$RUNTIME_PREFIX" \
  --dir /galaxy2 \
  --ro-bind "$PROJECT_ROOT/src" /galaxy2/src \
  --ro-bind "$R2_WHEEL" /galaxy2/r2_core.whl \
  --setenv HOME /nonexistent \
  --setenv PYTHONNOUSERSITE 1 \
  --setenv PYTHONPATH /galaxy2/r2_core.whl:/galaxy2/src \
  "$RUNTIME_PREFIX/bin/python" -c "
from pathlib import Path
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE
assert CORE_WHEEL_ACTIVE
assert not Path('$FORBIDDEN').exists()
import neurodev_galaxy2.cli as cli
cli.main(['audit-isolation', '--require-core-wheel'])
"
