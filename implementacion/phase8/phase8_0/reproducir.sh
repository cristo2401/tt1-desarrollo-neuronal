#!/usr/bin/env bash
set -euo pipefail
stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"$stage/run.sh" run --panel integridad
"$stage/run.sh" audit --etapa previa
"$stage/run.sh" run --panel piloto --workers 6
"$stage/run.sh" audit --etapa escala
"$stage/run.sh" audit --etapa cierre
"$stage/run.sh" test --disable-warnings
"$stage/run.sh" report
"$stage/run.sh" audit --etapa verificar
