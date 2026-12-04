#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES=""
exec "${TT1_PYTHON:-python}" -m pytest tests -q "$@"
