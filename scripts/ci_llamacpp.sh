#!/usr/bin/env bash
# Run from the FreeANE root with an existing llama.cpp freeane checkout.
set -euo pipefail
llama=${1:?usage: bash scripts/ci_llamacpp.sh PATH_TO_LLAMA_CPP [--build-only]}
[[ $# == 1 || ( $# == 2 && $2 == --build-only ) ]] || exit 2
test -f "$llama/ggml/src/ggml-freeane/ggml-freeane.cpp"
mkdir -p .ci/results
git -C "$llama" rev-parse HEAD | tee .ci/results/llama-revision.log
git -C "$llama" status --short >> .ci/results/llama-revision.log
bash scripts/ci_build.sh
for mode in linked dl; do
    dl=OFF
    targets=(test-backend-ops)
    if [[ $mode == dl ]]; then
        dl=ON
        targets+=(ggml-freeane ggml-cpu llama-simple llama-bench)
    fi
    cmake -S "$llama" -B ".ci/$mode" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_FREEANE=ON -Dfreeane_DIR="$PWD/.ci/prefix/lib/cmake/freeane" \
        -UFREEANE_SOURCE -UFREEANE_BACKEND -UFREEANE_SUM_ROWS \
        -DGGML_BACKEND_DL="$dl" -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF \
        -DGGML_BLAS=OFF -DLLAMA_BUILD_SERVER=OFF
    cmake --build ".ci/$mode" -j4 --target "${targets[@]}"
done
if [[ ${2:-} == --build-only ]]; then exit 0; fi
ctest --test-dir .ci/build -V --no-tests=error | tee .ci/results/ctest.log
python3 scripts/ci_hardware.py
