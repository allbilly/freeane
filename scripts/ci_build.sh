#!/usr/bin/env bash
set -euo pipefail
dir=.ci/build
flags=(-DCMAKE_BUILD_TYPE=Release)
if [[ ${1:-} == sanitize ]]; then
    dir=.ci/sanitize
    flags=(-DCMAKE_BUILD_TYPE=Debug '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer')
fi
cmake -S . -B "$dir" "${flags[@]}" -DBUILD_TESTING=ON -DFREEANE_BACKEND=HW -DFREEANE_RAW_PROBES=OFF
cmake --build "$dir" -j4
ctest --test-dir "$dir" --output-on-failure -R '^api$' --no-tests=error
if [[ $dir == .ci/build ]]; then
    cmake --install "$dir" --prefix "$PWD/.ci/prefix"
fi
