#!/usr/bin/env bash
set -euo pipefail
llama=${1:?llama.cpp checkout required}
test "$(git -C "$llama" rev-parse HEAD)" = "$(head -1 .ci/results/llama-revision.log)"
# Build only the GPU plugin. All measurements use the same dl executable.
if [[ $(uname -s) == Darwin ]]; then
    gpu=metal
    flags=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_VULKAN=OFF)
else
    gpu=vulkan
    flags=(-DGGML_METAL=OFF -DGGML_VULKAN=ON)
fi
cmake -S "$llama" -B .ci/gpu -DCMAKE_BUILD_TYPE=Release \
    -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_FREEANE=OFF \
    -DGGML_BLAS=OFF -DLLAMA_BUILD_SERVER=OFF "${flags[@]}"
cmake --build .ci/gpu --target "ggml-$gpu" -j4
python3 scripts/ci_hardware.py --bench
