#!/usr/bin/env bash
# A private import path for the v8 observer. Never source this file in a platform shell.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    echo 'Run module2_v8/run.sh as an executable.' >&2
    return 2
fi
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
export ARENA_V8_DATA="${ARENA_V8_DATA:-$root/../.cache/module2_v8}"
lib="$ARENA_V8_DATA/lib"
src="$root/src/arena_human_model/arena_human_model/module_ii"
export PYTHONPATH="$root/src/arena_human_model:$root/src/arena_module2_perception:$root/src/arena_module2_validation${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${M2_BATCH_THREADS:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${V8_PYTHON:-python3}"
mode="${1:-help}"
if (( $# )); then shift; fi
case "$mode" in
    build|build-avx512)
        mkdir -p "$lib"
        flags=(-std=c++17 -O3 -fPIC -shared -fopenmp)
        file=sde_batch_kernel.cpp
        dest=sde_batch.so
        if [[ "$mode" == build-avx512 ]]; then
            grep -qw avx512f /proc/cpuinfo || { echo 'AVX-512F unavailable' >&2; exit 1; }
            file=sde_particles.cpp
            dest=sde_particles_avx512.so
            flags+=(-fno-math-errno -ffp-contract=off -mavx512f -DM2_VECTOR_LIBM)
        fi
        tmp="$(mktemp "$lib/$dest.XXXXXXXX")"
        trap 'unlink "$tmp"' EXIT
        link=()
        if [[ "$mode" == build-avx512 ]]; then link+=(-lmvec); fi
        "${M2_KERNEL_CXX:-/usr/bin/g++}" "${flags[@]}" "$src/$file" "${link[@]}" -o "$tmp"
        if [[ -e "$lib/$dest" ]]; then
            cmp "$tmp" "$lib/$dest" || { echo 'Use a fresh ARENA_V8_DATA directory for a different build.' >&2; exit 2; }
        else
            ln "$tmp" "$lib/$dest"
        fi
        sha256sum "$lib/$dest"
        exit 0 ;;
    verify) cd "$root"; exec sha256sum --quiet -c SHA256SUMS ;;
    beacon) exec "$py" -m arena_module2_perception.peer_beacon_node "$@" ;;
    display) exec "$py" -m arena_module2_perception.v8_display "$@" ;;
    markers) exec "$py" -m arena_module2_perception.foxglove_viz_node --no-gt "$@" ;;
    observer|check|check-ros|python) ;;
    *) echo "Usage: $0 {verify|build|build-avx512|check|check-ros|python|observer|beacon|markers|display} [args ...]" >&2; exit 2 ;;
esac
[[ -f "$lib/sde_batch.so" ]] || { echo "Run $root/run.sh build first." >&2; exit 1; }
case "$mode" in
    check) exec "$py" "$root/tests/check_core.py" ;;
    check-ros) exec "$py" "$root/tests/check_ros.py" ;;
    python) exec "$py" "$@" ;;
    observer)
        exec "$py" -m arena_module2_perception.v8_node --classifier v8 --sensor-mode lidar3d \
            --mount-z 0.3485 --enable-sde --map-yaml "$root/../config/maps/map.yaml" "$@" ;;
esac
