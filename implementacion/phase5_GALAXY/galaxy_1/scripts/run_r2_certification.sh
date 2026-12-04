#!/usr/bin/env bash
set -euo pipefail

readonly EXPECTED_ACK="TECHNICAL_CERTIFICATION_NO_TRAINING"
if [[ "${GALAXY1_R2_ACK:-}" != "${EXPECTED_ACK}" ]]; then
  echo "Refusing to run: set GALAXY1_R2_ACK=${EXPECTED_ACK}" >&2
  exit 64
fi

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly WORKSPACE_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
readonly CONFIG="${PROJECT_DIR}/configs/r2_certification.json"
readonly SEALED_ROOT="${WORKSPACE_DIR}/phase5_GALAXY/galaxy_1_sealed"
readonly OUTPUT_ROOT="${GALAXY1_R2_OUTPUT_ROOT:-${PROJECT_DIR}/artifacts/r2_certification}"
readonly ISOLATION_AUDIT="${OUTPUT_ROOT}/isolation_audit.json"
readonly CERTIFICATION="${OUTPUT_ROOT}/certification.json"

if [[ -e "${OUTPUT_ROOT}" ]]; then
  echo "Refusing to reuse or overwrite campaign root: ${OUTPUT_ROOT}" >&2
  exit 65
fi
mkdir -p "${OUTPUT_ROOT}"

export PYTHONPATH="${PROJECT_DIR}/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mamba run -n ml-repro-pytorch python "${SCRIPT_DIR}/verify_r2_search_isolation.py" \
  --output "${ISOLATION_AUDIT}"
mamba run -n ml-repro-pytorch python "${SCRIPT_DIR}/run_r2_certification.py" \
  --config "${CONFIG}" \
  --output "${CERTIFICATION}" \
  --sealed-root "${SEALED_ROOT}" \
  --isolation-audit "${ISOLATION_AUDIT}"

echo "GALAXY.1-R2 technical certification finished: ${CERTIFICATION}"
