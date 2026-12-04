#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -ne 5 ]]; then
  echo "usage: $0 OUTPUT CONFIG SNAPSHOT JOB_INDEX DEVICE" >&2
  exit 64
fi
HOST_OUTPUT=$1
CONFIG=$2
SNAPSHOT=$3
JOB_INDEX=$4
DEVICE=$5
if [[ $DEVICE == cpu ]]; then
  VISIBLE_DEVICES=""
else
  VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
fi
RUNTIME_PREFIX=${GALAXY2_RUNTIME_PREFIX:?Launch through the configured mamba Python runtime}
R2_WHEEL="$PROJECT_ROOT/vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl"
mkdir -p "$HOST_OUTPUT"
exec bwrap --unshare-all --new-session --die-with-parent --cap-drop ALL \
  --proc /proc --dev-bind /dev /dev --ro-bind /sys /sys --tmpfs /tmp \
  --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 \
  --ro-bind "$RUNTIME_PREFIX" "$RUNTIME_PREFIX" \
  --dir /galaxy2 --ro-bind "$PROJECT_ROOT/src" /galaxy2/src \
  --ro-bind "$CONFIG" /galaxy2/config.json --ro-bind "$SNAPSHOT" /galaxy2/snapshot.json \
  --ro-bind "$R2_WHEEL" /galaxy2/r2_core.whl --bind "$HOST_OUTPUT" /output \
  --setenv HOME /nonexistent --setenv PYTHONNOUSERSITE 1 --setenv PYTHONHASHSEED 0 \
  --setenv CUDA_VISIBLE_DEVICES "$VISIBLE_DEVICES" \
  --setenv CUBLAS_WORKSPACE_CONFIG :4096:8 --setenv OMP_NUM_THREADS 1 \
  --setenv MKL_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --setenv NUMEXPR_NUM_THREADS 1 \
  --setenv PYTHONPATH /galaxy2/r2_core.whl:/galaxy2/src \
  "$RUNTIME_PREFIX/bin/python" -m neurodev_galaxy2.revision13 worker \
  --output /output --config /galaxy2/config.json --snapshot /galaxy2/snapshot.json \
  --job "$JOB_INDEX" --device "$DEVICE"
