#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
exec "${TT1_PYTHON:-python}" -m galaxy46r2.runtime_fix run
