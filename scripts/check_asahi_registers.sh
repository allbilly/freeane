#!/usr/bin/env bash
# Run from the FreeANE tree with the pinned, Linux-enabled whisper.cpp checkout.
set -euo pipefail
src=${1:?usage: bash scripts/check_asahi_registers.sh whisper.cpp model.bin [model.bin ...]}
shift
(( $# )) || { echo 'expected at least one tiny or base F16 checkpoint' >&2; exit 2; }
for model in "$@"; do
    [[ -r "$model" ]] || { echo "missing checkpoint: $model" >&2; exit 2; }
done
python3 -c 'import numpy'
bash scripts/build_fused.sh "$src" registers
export OPENBLAS_NUM_THREADS=1
export ANEFORGE_DYLIB="$PWD/.ci/fused-install/lib/libfreeane-whisper-native.so"
work=$(mktemp -d "$PWD/.ci/register-check.XXXXXXXX")
echo "Logs and local indexes: $work"
for model in "$@"; do
    run=$(mktemp -d "$work/model.XXXXXXXX")
    export ANEFORGE_ENCODER="$run/index"
    echo "Testing $model in $run"
    python3 scripts/prepare_native.py "$model" "$ANEFORGE_ENCODER"
    if [[ "${FREEANE_PROFILE:-}" == 1 || "${FREEANE_DUMP:-}" == 1 ]]; then
        export FREEANE_H13G_DUMP_DIR="$run/dumps"
    fi
    modes=(0 register-ffn register-attention registers)
    candidate=(--registers)
    if grep -q '^FREEANE_V1 384 4 ' "$run/index/encoder.idx"; then
        modes+=(register-hybrid)
        candidate+=(--register-component hybrid)
    fi
    for mode in "${modes[@]}"; do
        echo "Zero-mel smoke test: $mode"
        FREEANE_NATIVE_GRAPH="$mode" .ci/register-runtime/test-dispatch \
            "$ANEFORGE_DYLIB" "$ANEFORGE_ENCODER" 2>&1 | tee "$run/$mode.log"
        case "$mode" in
            register-ffn|registers|register-hybrid) grep -Eq '^FreeANE segment FFN: [24] completed blocks$' "$run/$mode.log" ;;
        esac
        case "$mode" in
            register-attention|registers) grep -Eq '^FreeANE attention: [46] completed blocks$' "$run/$mode.log" ;;
            register-hybrid) grep -q '^FreeANE attention: 3 completed blocks$' "$run/$mode.log" ;;
        esac
    done
    read -r -a backends < .ci/fused-backends || true
    for mode in native registers; do
        flags=(--native --host-attention)
        if [[ "$mode" == registers ]]; then flags=("${candidate[@]}"); fi
        python3 -u scripts/ci_fused.py --binary .ci/fused-w/bin/fused-bench \
            --audio "$src/samples/jfk.wav" --model "$model" --encoder "$ANEFORGE_ENCODER" \
            --dispatch "$ANEFORGE_DYLIB" "${flags[@]}" "${backends[@]}" --strict 2>&1 | tee "$run/$mode-bench.log"
    done
done
