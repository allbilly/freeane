# Base M1 Asahi prefill replay

FreeANE `258dbe5`, Linux `7.3.8+`, llama.cpp `157b99a25`, same model
SHA-256 and benchmark settings as the [macOS trace](../README.md).
Four threads pinned to CPUs 4–7, `GOMP_SPINCOUNT=0`, Flash Attention on,
one ANE client. The CPU governor was `schedutil`; clocks and thermals
were uncontrolled. Keep the 16-engine KernelDMA layout and driver fixed.

## Where the gap was

The [unmodified adapter trace](trials.csv) shows the same 151 calls as
macOS, with 356 Linux submissions. Median native prompt time was 259.65 ms:
119.86 ms inside `freeane_run` and 140.45 ms outside, versus 106.33 and
101.47 ms on macOS (independent medians). Splitting into 32-row calls
raised Linux submissions to 5,621 and prompt time to 467.11 ms. This
pointed to CPU attention and copying as the larger opportunity. Host
load matters: an earlier default-spin replay ranged from 951 to 1,342
tok/s. These traces cannot isolate the effect of OpenMP spin policy.

## Uninstrumented llama-bench

[All samples](comparison.csv) in run order, five repetitions per block,
forward then reverse order. Medians across ten trials per configuration:

| Build | pp512 tok/s | tg128 tok/s |
| --- | ---: | ---: |
| `dl/bin`: original | 2,058.94 | 62.21 |
| `pp-both`: mask, row maximum and FFN changes | 2,387.41 | 62.39 |
| `pp-k`: also transpose FP16 keys with NEON | 2,465.98 | 62.42 |

The full patch gained 19.8%. Its two pp512 block medians were 2,461.76
and 2,477.26. The matched macOS trace measured 2,465.84; the older
2,539 result is still 2.9% higher. These are separate hosts and the
macOS run included tracing. Decode varied down to 48.43 tok/s in one
trial. Treat parity as specific to this workload and run.

The [patch](../../../../scripts/llama-m1-prefill.patch) changes llama.cpp.
It checks every mask element before skipping all-negative-infinity tiles
or bypassing all-zero masks, vectorizes the score maximum and packs four
FP16 key rows at a time. The Linux adapter keeps the two 1536×576 FFN
projections separate at M ≥ 512: each already takes three slices, saving
the fused scratch copy at the same submission count. K/V stays fused.
The FreeANE ABI and device commands are unchanged.

The candidate plugin passed 161/161 FreeANE `MUL_MAT` cases. CPU,
unmodified FreeANE and candidate produced identical eight-token greedy
completions for the `ci_hardware.py` prompt and that prompt repeated 16
times (512 tokens). This checks generated text, not full logits or all
attention variants.

## Reproduce

From FreeANE with the matching llama.cpp commit available locally, use
a fresh checkout to keep the original adapter untouched. Run the trace
before applying the patch. The recorded experiment relinked just the
changed objects in isolated copies of the dynamic build.

```sh
export GOMP_SPINCOUNT=0
git clone --local "$HOME/llama.cpp" .ci/llama-m1
git -C .ci/llama-m1 checkout --detach 157b99a25
bash scripts/ci_llamacpp.sh "$PWD/.ci/llama-m1" --build-only
flock "$HOME/ane.lock" bash scripts/prefill_trace.sh .ci/replay
bench() {
  flock "$HOME/ane.lock" taskset -c 4-7 .ci/dl/bin/llama-bench \
    -m "$HOME/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf" \
    -p 512 -n 128 -r 5 -t 4 -fa 1 -dev FreeANE -ngl 99 -o json
}
bench
git -C .ci/llama-m1 apply "$PWD/scripts/llama-m1-prefill.patch"
cmake --build .ci/dl -j4 --target ggml-cpu ggml-freeane
bench
```

Use a clean `.ci/dl` and `.ci/linked` build tree when switching source
directories. Run `python3 scripts/prefill_summary.py docs/results/pp512/asahi`
to recompute the trace summary.
