#!/usr/bin/env bash
set -euo pipefail
p62_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
p53_dir="$p62_dir/../../phase5_GALAXY/galaxy_5/galaxy_5_3"
exec bash "$p53_dir/run.sh" "$p62_dir/run62.py" "$@"
