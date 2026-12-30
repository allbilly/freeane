#!/bin/bash
# One diagnostic chained-head attempt after a reboot, with dmesg capture.
# Use ONLY after a reboot (device wedged, refcount 1) and a passing
# baseline gate. Runs exactly one --chain-head attempt, then diffs
# dmesg pre/post to capture fault bank/status/IOVA. Requires sudo
# for dmesg (prompts for password once per capture).
set -euo pipefail
cd "$(dirname "$0")/.."
python=python3
if [[ -x .ci/whisper-venv/bin/python ]]; then python=.ci/whisper-venv/bin/python; fi
"$python" -c 'import numpy'
unset FREEANE_H13G_CHAIN_HEAD FREEANE_H13G_CHAIN_HEAD_CONFIRM FREEANE_CHAIN_HEAD_DIAGNOSTIC

OUT="docs/results/chained-head-capture-$(date +%Y%m%d-%H%M)"
mkdir "$OUT"
bash scripts/check-ane-driver.sh | tee "$OUT/driver.txt"

# 1. Pre-attempt dmesg snapshot.
sudo dmesg > "$OUT/dmesg-pre.txt"

# 2. Baseline gate: must be exactly 0 bad of 18432.
FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit | tee "$OUT/baseline.txt"
grep -q 'output: 0 bad of 18432$' "$OUT/baseline.txt" || { echo "baseline gate failed; aborting"; exit 1; }

# 3. Hybrid --strict control (single-tile). Must pass before the attempt.
LD_LIBRARY_PATH="$PWD/.ci/blas/usr/lib64" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 "$python" scripts/ci_fused.py \
  --binary .ci/fused-w/bin/fused-bench \
  --audio .ci/whisper/samples/jfk.wav \
  --model "$HOME/.cache/freeane/models/ggml-tiny.en.bin" \
  --encoder .ci/native-bundle \
  --dispatch .ci/fused-install/lib/libfreeane-whisper-native.so \
  --blas .ci/fused-plugins/bin/libggml-blas.so \
  --registers --register-component hybrid --strict \
  > "$OUT/hybrid-control.txt" 2>&1 || { echo "hybrid control failed; aborting"; exit 1; }

# 4. Exactly one double-confirmed chained-head attempt (expected to fail).
# FREEANE_CHAIN_HEAD_DIAGNOSTIC=1 is the only way past the hard-disable;
# ci_fused still sets both FREEANE_H13G_CHAIN_HEAD and _CONFIRM.
set +e
FREEANE_CHAIN_HEAD_DIAGNOSTIC=1 \
LD_LIBRARY_PATH="$PWD/.ci/blas/usr/lib64" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 "$python" scripts/ci_fused.py \
  --binary .ci/fused-w/bin/fused-bench \
  --audio .ci/whisper/samples/jfk.wav \
  --model "$HOME/.cache/freeane/models/ggml-tiny.en.bin" \
  --encoder .ci/native-bundle \
  --dispatch .ci/fused-install/lib/libfreeane-whisper-native.so \
  --blas .ci/fused-plugins/bin/libggml-blas.so \
  --registers --register-component hybrid --chain-head --strict \
  > "$OUT/chain-head-attempt.txt" 2>&1
rc=$?
echo "chain-head attempt exit: $rc"
set -e

# 5. Post-attempt dmesg snapshot and diff.
sudo dmesg > "$OUT/dmesg-post.txt"
diff "$OUT/dmesg-pre.txt" "$OUT/dmesg-post.txt" > "$OUT/dmesg-diff.txt" || true
grep -E 'tm wedged|iommu_map_sgtable|DART drain|DART fault|fault|ERANGE|Numerical|attention failed' \
  "$OUT/dmesg-diff.txt" > "$OUT/fault-evidence.txt" || true
echo "Captured in $OUT/ (fault-evidence.txt, dmesg-diff.txt, chain-head-attempt.txt)."
exit "$rc"
