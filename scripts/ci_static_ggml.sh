#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
runtime="$PWD/.ci/prefix/lib/cmake/freeane"
prefix="$PWD/.ci/static-install"
cmake -S "${1:-.ci/llama.cpp}" -B .ci/ggml-export -DBUILD_SHARED_LIBS=OFF \
    -DGGML_FREEANE=ON -Dfreeane_DIR="$runtime" -DGGML_METAL=OFF -DGGML_BLAS=OFF \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build .ci/ggml-export --target ggml -j3
cmake --install .ci/ggml-export/ggml
cmake -S tests/ggml-consumer -B .ci/ggml-consumer \
    -Dggml_DIR="$prefix/lib/cmake/ggml" -Dfreeane_DIR="$runtime"
cmake --build .ci/ggml-consumer
.ci/ggml-consumer/consumer
