#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
R2_WHEEL=$(find "$PROJECT_ROOT/vendor/r2_core" -maxdepth 1 -name '*.whl' -print -quit)
RUNTIME_PREFIX=$(mamba run -n ml-repro-pytorch python -c 'import sys; print(sys.prefix)')

if [[ $# -ne 5 ]]; then
  echo "usage: $0 HOST_OUTPUT SEED METHOD CERTIFICATION_SHA256 CONFIG" >&2
  exit 64
fi
HOST_OUTPUT=$1
SEED=$2
METHOD=$3
CERTIFICATION_SHA256=$4
CAMPAIGN_CONFIG=$5
if [[ ${GALAXY2_ACKNOWLEDGE:-} != RETROSPECTIVE_NON_CONFIRMATORY_UPDATE_SEARCH ]]; then
  echo "isolated worker requires the canonical Gate-U acknowledgement" >&2
  exit 64
fi
if [[ ! $CERTIFICATION_SHA256 =~ ^[0-9a-f]{64}$ ]]; then
  echo "OptimizerUpdateIR certification SHA-256 is invalid" >&2
  exit 65
fi
if [[ -z "$R2_WHEEL" || ! -f "$R2_WHEEL" || ! -f "$CAMPAIGN_CONFIG" ]]; then
  echo "Gate-U isolated dependencies are missing" >&2
  exit 65
fi
if ! command -v bwrap >/dev/null 2>&1; then
  echo "bubblewrap is required for the canonical update-search worker" >&2
  exit 69
fi
if [[ -e "$HOST_OUTPUT" ]]; then
  echo "Refusing to reuse isolated lineage output: $HOST_OUTPUT" >&2
  exit 73
fi
mkdir -p "$HOST_OUTPUT"

bwrap \
  --unshare-all \
  --new-session \
  --die-with-parent \
  --cap-drop ALL \
  --proc /proc \
  --dev-bind /dev /dev \
  --ro-bind /sys /sys \
  --tmpfs /tmp \
  --ro-bind /usr /usr \
  --ro-bind /lib /lib \
  --ro-bind /lib64 /lib64 \
  --ro-bind "$RUNTIME_PREFIX" "$RUNTIME_PREFIX" \
  --dir /galaxy2 \
  --ro-bind "$PROJECT_ROOT/src" /galaxy2/src \
  --ro-bind "$R2_WHEEL" /galaxy2/r2_core.whl \
  --ro-bind "$CAMPAIGN_CONFIG" /galaxy2/gate_u_discovery.json \
  --bind "$HOST_OUTPUT" /output \
  --setenv HOME /nonexistent \
  --setenv PYTHONNOUSERSITE 1 \
  --setenv PYTHONHASHSEED 0 \
  --setenv CUBLAS_WORKSPACE_CONFIG :4096:8 \
  --setenv OMP_NUM_THREADS 1 \
  --setenv MKL_NUM_THREADS 1 \
  --setenv OPENBLAS_NUM_THREADS 1 \
  --setenv NUMEXPR_NUM_THREADS 1 \
  --setenv PYTHONPATH /galaxy2/r2_core.whl:/galaxy2/src \
  --setenv GALAXY2_ACKNOWLEDGE RETROSPECTIVE_NON_CONFIRMATORY_UPDATE_SEARCH \
  "$RUNTIME_PREFIX/bin/python" -m neurodev_galaxy2.cli search-update-lineage \
    --canonical \
    --seed "$SEED" \
    --method "$METHOD" \
    --device cuda \
    --certification-sha256 "$CERTIFICATION_SHA256" \
    --campaign-config /galaxy2/gate_u_discovery.json \
    --output-root /output
