#!/usr/bin/env bash
set -euo pipefail

phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
verification_tmp="$(mktemp -d /tmp/phase5sol1_verify.XXXXXX)"
trap 'rm -rf -- "${verification_tmp}"' EXIT

export PYTHONPATH="${phase_root}/src:${phase_root}/../phase5_sol/src:${phase_root}/../phase5_89/src:${phase_root}/../phase5/src"
export MYPYPATH="${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${phase_root}"
for script in scripts/*.sh; do
  bash -n "${script}"
done
for config in configs/*.json; do
  jq -e . "${config}" >/dev/null
done
mamba run -n ml-repro-pytorch ruff check .
mamba run -n ml-repro-pytorch mypy --strict src
mamba run -n ml-repro-pytorch pytest -q
mamba run -n ml-repro-pytorch python -m neurodev_phase5sol1.cli \
  verify-project \
  --project-root "${phase_root}" \
  --snapshot "${phase_root}/configs/project_snapshot_prerun_v2.json"
mamba run -n ml-repro-pytorch python -m neurodev_phase5sol1.cli \
  audit-upstream \
  --manifest "${phase_root}/configs/upstream_manifest.json" \
  --output "${verification_tmp}/upstream_audit.json"
mamba run -n ml-repro-pytorch python -m neurodev_phase5sol1.cli \
  audit-historical \
  --workspace-root "${phase_root}/.." \
  --output "${verification_tmp}/historical_audit.json"
