#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "${TT1_PYTHON:-python}" -m galaxy35r2.execution2 learn "$@"
