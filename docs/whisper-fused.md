# Experimental fused Whisper encoder

The default build is unchanged. `FREEANE_WHISPER=ON` adds the C API in
`freeane_whisper.h`. `WHISPER_FREEANE=ON` enables the matching whisper.cpp
adapter. One context owns a compiled program and its buffers. Keep it alive
across clips and serialize calls. Each full 30-second window takes one host
submission; cross-attention K/V preparation and decoding stay on CPU.

Use **trusted local artifacts matching the exact checkpoint**. The runtime
checks dimensions, not model identity. English and multilingual checkpoints
can have identical dimensions. No weights or compiled models ship here.
This graph fails the 0.5% raw logit NRMSE gate. Use only for experiments.

## Build from the FreeANE root

```sh
git clone https://github.com/ggml-org/whisper.cpp .ci/whisper-fused
git -C .ci/whisper-fused checkout c331e9ca30b539cb5104150cabd654b6d6cd011c
git -C .ci/whisper-fused apply "$PWD/scripts/whisper-fused.patch"
bash scripts/build_fused.sh .ci/whisper-fused
FREEANE_ENCODER="$BUNDLE" .ci/fused-w/bin/whisper-cli -ng -t 4 \
  -m "$MODEL" -f .ci/whisper-fused/samples/jfk.wav
```

The patch targets the pinned revision above. Skip checkout and patch
steps when using that branch directly. Disable competing external encoders.
On macOS use an ANEForge channels-first export (`model.mil`, `weights.bin`,
`ports.txt`, `pos.f16`) as produced for whisper.cpp PR 3905. FreeANE stages
the MIL and compiles through AppleNeuralEngine, with no E5RT shim or GPU.
The saved HWX is not a macOS input. FreeANE tries the system program cache
first, compiling on a miss. A fresh tiny graph took 6.08 s in the standalone
test; opening it again in a new process took 63 ms including one submission.

### Precision-oriented hybrid on macOS

Unset `FREEANE_ENCODER` and `ANEFORGE_ENCODER`, then set `FREEANE_FFN=1`
with `-ng` and an FP16 tiny.en or base.en model. No bundle is needed.
This fuses the up projection, bias, GELU and down projection on ANE in
encoder blocks starting at index 3. The remaining arithmetic, including
the output bias, stays on the host. Earlier blocks amplified rounding error
on the evaluation clips. The split was selected on these clips and needs
independent validation. Do not enable both modes together.

Run `scripts/ci_fused.py` as below with `--ffn` instead of `--encoder "$BUNDLE"`.
The strict hybrid test checks the original, its first five seconds and a
repeat with one second of silence. On M1 the observed maximum errors were
0.1571% (80 vectors, tiny.en) and 0.2405% (82 vectors, base.en).
Warm totals were 183.21 vs 178.33 ms CPU and 350.48 vs 358.06 ms CPU.
For a full-graph comparison add `--aneforge /path/to/libane_e5rt_dispatch.dylib`
to the bundle command. The harness uses the same bundle, CPU decoder and
BLAS plugin and reports whether the traces are identical.

On base M1 Asahi Linux, set `FREEANE_ASAHI_SOURCE` to the external
`ane/whisper` source directory (tested for syntax with `6d69a20`, default
`~/ane/whisper`). Follow its `docs/pr3905-packing.md` to repack the matching
multilingual checkpoint, prepare a native replay directory and verify the
fixtures before hardware use. `BUNDLE` is that directory containing
`native-layout.txt` and payloads, not the raw HWX or zeroed template.
The external source is a build dependency; check its terms before redistribution.
Linux hardware execution and the multilingual benchmark remain unverified.

## Reproduce the M1 comparison

Requires Python with NumPy. The optional `--matmul` flag takes a compatible
llama.cpp FreeANE plugin. Use the optimized projection prototype to reproduce
the table; hardware CI uses its selected adapter. Omit Metal and BLAS arguments
on Asahi. Logs go to `.ci/results/`.

```sh
python3 scripts/ci_fused.py --binary .ci/fused-w/bin/fused-bench \
  --audio .ci/whisper-fused/samples/jfk.wav --encoder "$BUNDLE" --model "$MODEL" \
  --blas .ci/fused-plugins/bin/libggml-blas.so \
  --metal .ci/fused-plugins/bin/libggml-metal.so --matmul "$PLUGIN" --strict
```

The manual hardware workflow's `fused_whisper` input runs the strict gate
after approval. Provision `$HOME/.local/share/freeane/base.en` on macOS or
`$HOME/.local/share/freeane/base` and `~/ane/whisper/models/ggml-base.bin`
on Asahi. The strict run currently exits nonzero on M1 by design.

M1, JFK 11 s, greedy, four threads. Median wall time in `whisper_full`
over two reversed rounds of five runs, excluding two warmups per round.
The first warmup captures all 25 raw decoder vectors per English model.

| Model | Fused | Metal | CPU + BLAS | Projection prototype | Fused encode | Fused max NRMSE |
|---|---:|---:|---:|---:|---:|---:|
| tiny.en | 72.13 ms | 167.48 ms | 174.10 ms | 199.86 ms | 16.11 ms | 3.0579% |
| base.en | 121.89 ms | 265.32 ms | 343.52 ms | 378.08 ms | 35.10 ms | 1.9127% |

All normalized words and raw argmaxes matched on this clip. These baseline
times exclude initialization. In subsequent matched runs, full FreeANE and
ANEForge produced identical logits and neither consistently won on latency.
