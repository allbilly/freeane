#!/usr/bin/env bash
set -euo pipefail
src=${1:?path to whisper.cpp}
mode=${2:-native}
runtime=.ci/fused-runtime
options=()
if [[ $(uname -s) == Darwin ]]; then
    mode=${2:-experimental}
    options+=(-DFREEANE_WHISPER_MIL=ON)
elif [[ "$mode" == experimental || "$mode" == dispatch ]]; then
    echo "Full-graph $mode requires macOS; use native or registers on Linux" >&2
    exit 2
fi
case "$mode" in
    experimental) use_api=ON ;;
    dispatch) use_api=OFF ;;
    native|registers)
        [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
            echo "$mode requires ARM64 Linux" >&2; exit 2;
        }
        grep -q '__linux__' "$src/src/aneforge/whisper-aneforge.cpp" || {
            echo "apply scripts/whisper-linux.patch to the whisper.cpp checkout first" >&2; exit 2;
        }
        use_api=OFF
        runtime=.ci/register-runtime
        options=(-DFREEANE_H13G_SEGMENTS=ON -DBUILD_SHARED_LIBS=ON)
        if [[ "$mode" == native ]]; then
            runtime=.ci/native-runtime
        fi
        if [[ "${FREEANE_PROFILE:-}" == 1 ]]; then
            options+=(-DFREEANE_WHISPER_PROFILE=ON -DFREEANE_KDM_PROFILE=ON)
        fi
        if [[ "${FREEANE_KDM_PROFILE:-}" == 1 ]]; then
            options+=(-DFREEANE_KDM_PROFILE=ON)
        fi
        ;;
    *) echo "expected experimental, dispatch, native or registers" >&2; exit 2 ;;
esac
if [[ $(uname) == Darwin && "${FREEANE_PROFILE:-}" == 1 ]]; then
    # macOS dispatch/experimental builds have no Linux native/registers
    # case above; profile the native library used as --dispatch.
    options+=(-DFREEANE_WHISPER_PROFILE=ON)
fi
prefix="$PWD/.ci/fused-install"
build=.ci/fused-w
cmake -S . -B "$runtime" "${options[@]}" \
    -DFREEANE_WHISPER=ON \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$runtime" --target install -j4
ctest --test-dir "$runtime" -R 'encoder-contract|whisper.*-abi|h13g-segments|whisper-qualification' --output-on-failure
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
elif [[ -n ${FREEANE_WHISPER_BLAS:-} ]]; then
    # Keep threaded BLAS for ggml separate from the serial calls inside
    # the native encoder's four-worker attention loop.
    [[ -f "$FREEANE_WHISPER_BLAS" ]] || { echo "Missing OpenBLAS library" >&2; exit 2; }
    cmake -S "$src" -B .ci/fused-plugins -DCMAKE_BUILD_TYPE=Release \
        -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_BLAS=ON \
        -DGGML_BLAS_VENDOR=OpenBLAS -DBLAS_openblas_LIBRARY:FILEPATH="$FREEANE_WHISPER_BLAS" \
        -DWHISPER_BUILD_SERVER=OFF
    cmake --build .ci/fused-plugins --target ggml-blas -j4
    echo '--blas .ci/fused-plugins/bin/libggml-blas.so' > .ci/fused-backends
fi
c++ -std=c++17 -O3 scripts/fused_bench.cpp -I"$src/include" -I"$src/ggml/include" \
    -L"$build/bin" "-Wl,-rpath,$rpath" -lwhisper -lggml -lggml-base -o "$build/bin/fused-bench"
