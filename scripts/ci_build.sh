#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=.ci/build
flags=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF)
if [[ ${1:-} == sanitize ]]; then
    dir=.ci/sanitize
    sanitize='-fsanitize=address,undefined -fno-omit-frame-pointer'
    flags=(-DCMAKE_BUILD_TYPE=Debug -DBUILD_SHARED_LIBS=OFF "-DCMAKE_C_FLAGS=$sanitize" "-DCMAKE_CXX_FLAGS=$sanitize")
elif [[ ${1:-} == shared ]]; then
    dir=.ci/shared
    flags=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON)
fi
cmake -S . -B "$dir" "${flags[@]}" -DBUILD_TESTING=ON -DFREEANE_BACKEND=HW -DFREEANE_RAW_PROBES=OFF
cmake --build "$dir" -j4
ctest --test-dir "$dir" --output-on-failure -E '^hardware' --no-tests=error
if [[ $dir != .ci/sanitize ]]; then
    prefix="$PWD/.ci/prefix"
    if [[ $dir == .ci/shared ]]; then prefix="$PWD/.ci/shared-prefix"; fi
    cmake --install "$dir" --prefix "$prefix"
    for lang in C CXX; do
        consumer="$dir/consumer-$lang"
        cmake -S tests/consumer -B "$consumer" -DCONSUMER_LANGUAGE="$lang" \
            -Dfreeane_DIR="$prefix/lib/cmake/freeane"
        cmake --build "$consumer"
        ctest --test-dir "$consumer" --output-on-failure --no-tests=error
    done
fi
