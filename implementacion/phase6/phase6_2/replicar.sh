#!/usr/bin/env bash
set -euo pipefail
teaching_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
native_dir="$teaching_dir/../../phase5_GALAXY/galaxy_5/galaxy_5_3"
case "${1:-all}" in
    all)
        bash "$teaching_dir/run.sh" all
        bash "$teaching_dir/refinar.sh" all
        bash "$native_dir/run.sh" "$teaching_dir/curriculum62.py"
        bash "$native_dir/run.sh" "$teaching_dir/figure62.py"
        bash "$teaching_dir/run.sh" test
        bash "$native_dir/run.sh" "$teaching_dir/delivery62.py" --create
        ;;
    verify)
        bash "$teaching_dir/run.sh" verify
        bash "$teaching_dir/refinar.sh" verify
        bash "$native_dir/run.sh" "$teaching_dir/curriculum62.py" --verify
        bash "$teaching_dir/run.sh" test
        bash "$native_dir/run.sh" "$teaching_dir/delivery62.py"
        ;;
    *)
        echo 'Uso: replicar.sh [all|verify]' >&2
        exit 2
        ;;
esac
