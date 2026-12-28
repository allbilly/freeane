#!/usr/bin/env bash
set -euo pipefail
src=${1:?path to whisper.cpp}
mode=${2:-experimental}
case "$mode" in
    experimental) use_api=ON ;;
    dispatch) use_api=OFF ;;
    *) echo "expected experimental or dispatch" >&2; exit 2 ;;
esac
prefix="$PWD/.ci/fused-install"
build=.ci/fused-w
cmake -S . -B .ci/fused-runtime -DFREEANE_WHISPER=ON \
    -DFREEANE_WHISPER_NATIVE=ON \
    -DFREEANE_ASAHI_SOURCE="${FREEANE_ASAHI_SOURCE:-$HOME/ane/whisper}" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build .ci/fused-runtime --target install -j4
ctest --test-dir .ci/fused-runtime -R 'encoder-contract|whisper.*-abi' --output-on-failure
cmake -S "$src" -B "$build" -DCMAKE_PREFIX_PATH="$prefix" -DWHISPER_FREEANE="$use_api" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON \
    -DGGML_METAL=OFF -DGGML_BLAS=OFF -DWHISPER_BUILD_SERVER=OFF
cmake --build "$build" --target whisper-cli ggml-cpu -j4
rpath='$ORIGIN'
: > .ci/fused-backends
if [[ $(uname) == Darwin ]]; then
    rpath=@loader_path
    # Keep optional plugins outside the executable's discovery directory.
    cmake -S "$src" -B .ci/fused-plugins -DCMAKE_BUILD_TYPE=Release \
        -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_BLAS=ON \
        -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DWHISPER_BUILD_SERVER=OFF
    cmake --build .ci/fused-plugins --target ggml-metal ggml-blas -j4
    echo '--blas .ci/fused-plugins/bin/libggml-blas.so --metal .ci/fused-plugins/bin/libggml-metal.so' > .ci/fused-backends
fi
c++ -std=c++17 -O3 scripts/fused_bench.cpp -I"$src/include" -I"$src/ggml/include" \
    -L"$build/bin" "-Wl,-rpath,$rpath" -lwhisper -lggml -lggml-base -o "$build/bin/fused-bench"
