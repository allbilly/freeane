#!/bin/bash
# Run only after recovery on a healthy T8103. Never retry a failed submission.
set -euo pipefail
cd "$(dirname "$0")/.."
unset FREEANE_H13G_CHAIN_HEAD FREEANE_H13G_CHAIN_HEAD_CONFIRM FREEANE_CHAIN_HEAD_DIAGNOSTIC
case "${1:-hybrid}" in
    hybrid|all-ffn0|all-ffn1|hybrid-ffn0|hybrid-ffn1) component=(--register-component "${1:-hybrid}") ;;
    registers) component=() ;;
    *) exit 2 ;;
esac
baseline=$(FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit)
echo "$baseline"
grep -q 'output: 0 bad of 18432$' <<<"$baseline"
export LD_LIBRARY_PATH="$PWD/.ci/blas/usr/lib64" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-20000}"
exec taskset -c 4-7 ~/ane/.venv/bin/python scripts/ci_fused.py \
    --binary .ci/fused-w/bin/fused-bench --audio .ci/whisper/samples/jfk.wav \
    --model .ci/whisper-ci-mnt/models/ggml-tiny.en.bin --encoder .ci/native-bundle \
    --dispatch .ci/fused-install/lib/libfreeane-whisper-native.so \
    --blas .ci/fused-plugins/bin/libggml-blas.so --registers "${component[@]}" --strict
