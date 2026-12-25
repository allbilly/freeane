#!/usr/bin/env bash
# Run from the FreeANE root with an existing llama.cpp freeane-fea/quantized-fusion checkout.
set -euo pipefail
llama=${1:?usage: bash scripts/ci_llamacpp.sh PATH_TO_LLAMA_CPP [--build-only|--ops-only|--prepare-hardware]}
[[ $# == 1 || ( $# == 2 && ( $2 == --build-only || $2 == --ops-only || $2 == --prepare-hardware ) ) ]] || exit 2
test -f "$llama/ggml/src/ggml-freeane/ggml-freeane.cpp"
if [[ $(uname -s) == Linux && ( $# == 1 || ${2:-} == --prepare-hardware ) ]]; then
    bash scripts/ci_check_vulkan.sh
fi
mkdir -p .ci/results
revision=.ci/results/llama-revision.log
modes=(linked dl)
if [[ ${2:-} == --ops-only ]]; then
    revision=.ci/results/llama-baseline-revision.log
    modes=(baseline-linked)
fi
git -C "$llama" rev-parse HEAD | tee "$revision"
git -C "$llama" status --short >> "$revision"
bash scripts/ci_build.sh
for mode in "${modes[@]}"; do
    dl=OFF
    targets=(test-backend-ops)
    if [[ $mode == dl ]]; then
        dl=ON
        targets+=(ggml-freeane ggml-cpu llama-simple llama-bench llama-perplexity)
    fi
    cmake -S "$llama" -B ".ci/$mode" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_FREEANE=ON -Dfreeane_DIR="$PWD/.ci/prefix/lib/cmake/freeane" \
        -UFREEANE_SOURCE -UFREEANE_BACKEND -UFREEANE_SUM_ROWS \
        -DGGML_BACKEND_DL="$dl" -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF \
        -DGGML_BLAS=OFF -DLLAMA_BUILD_SERVER=OFF
    cmake --build ".ci/$mode" -j4 --target "${targets[@]}"
done
if [[ ${2:-} == --build-only ]]; then exit 0; fi
if [[ ${2:-} == --ops-only ]]; then
    python3 -c 'from scripts.ci_hardware import check_ops; check_ops("baseline-linked")'
    exit 0
fi
ctest --test-dir .ci/build -V --no-tests=error | tee .ci/results/ctest.log
if [[ ${2:-} == --prepare-hardware ]]; then exit 0; fi
python3 scripts/ci_hardware.py --ppl
bash scripts/ci_bench.sh "$llama"
