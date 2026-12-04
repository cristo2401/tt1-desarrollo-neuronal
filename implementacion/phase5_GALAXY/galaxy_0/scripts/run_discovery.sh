#!/usr/bin/env bash
set -euo pipefail

if [[ "${PHASE5_GALAXY0_ACK:-}" != "RETROSPECTIVE_DISCOVERY" ]]; then
  echo "Set PHASE5_GALAXY0_ACK=RETROSPECTIVE_DISCOVERY to acknowledge scope." >&2
  exit 64
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
OUTPUT="${PHASE5_GALAXY0_OUTPUT:-${ROOT}/artifacts/discovery_v1}"

if [[ -e "${OUTPUT}/campaign.json" || -e "${OUTPUT}/analysis.json" ]]; then
  echo "Refusing to overwrite an existing GALAXY.0 campaign." >&2
  exit 65
fi

export PYTHONPATH="${ROOT}/src:${ROOT}/../../phase5_sol_1/src:${ROOT}/../../phase5_sol/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mamba run -n ml-repro-pytorch python -m neurodev_galaxy0.cli run \
  --config "${ROOT}/configs/discovery.json" \
  --output-root "${OUTPUT}" \
  --device cuda

mamba run -n ml-repro-pytorch python -m neurodev_galaxy0.cli analyze \
  --campaign "${OUTPUT}/campaign.json" \
  --output "${OUTPUT}/analysis.json"

echo "GALAXY.0 discovery complete: ${OUTPUT}"
