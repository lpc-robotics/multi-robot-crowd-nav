#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python="${M3_PYTHON:-python3}"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export ARENA_M3_KERNEL="$root/.cache/libsde_batch_kernel.so"
source_cpp="$root/src/arena_human_model/module_ii/sde_batch_kernel.cpp"

build() {
    mkdir -p "$root/.cache"
    "${CXX:-g++}" -O3 -std=c++17 -fopenmp -fPIC -shared -fno-math-errno -fno-trapping-math \
        "$source_cpp" -o "$ARENA_M3_KERNEL"
}

command="${1:-help}"
if (( $# )); then shift; fi
case "$command" in
    verify) (cd "$root" && sha256sum --check SHA256SUMS)
        exec "$python" "$root/evidence/verify.py" "$@" ;;
    build) build ;;
    test|experiment|python)
        if [[ ! -f "$ARENA_M3_KERNEL" || "$source_cpp" -nt "$ARENA_M3_KERNEL" ]]; then build; fi
        case "$command" in
            test) PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 exec "$python" -m pytest -q -p no:cacheprovider "$root/tests" "$@" ;;
            experiment) exec "$python" "$root/run_module3_experiments.py" "$@" ;;
            python) exec "$python" "$@" ;;
        esac ;;
    *) echo "Usage: $0 {verify|build|test|experiment [--r4 RUN_DIR]|python ...}" >&2; exit 2 ;;
esac
