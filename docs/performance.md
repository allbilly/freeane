# M1 measurements: SmolLM2 and GGML matmul

Two experiments answer different questions. `llama-bench` measures the entire
model. The [roofline](#prepared-matrix-multiplication) times individual GGML
graphs with synthetic inputs at the model's projection sizes. Do not convert
the graph rates into expected tokens/s.

## Model throughput

### F16 PR candidate on macOS 27.3.1

Apple M1 MacBook Air, llama.cpp `012ae5e28`, SmolLM2-135M-Instruct F16,
four threads, Flash Attention on, Metal and BLAS disabled. Single-row decode
used the CPU. Three paired trials gave these medians (range), in tokens/s:

| Workload | CPU | FreeANE enabled | Ratio |
| --- | ---: | ---: | ---: |
| pp512 | 421.597 (397.015–451.402) | 2562.220 (2483.780–2573.030) | 6.08× |
| tg128 | 178.499 (167.763–181.887) | 170.976 (166.966–174.618) | 0.96× |

Host load was high (5.40–5.47); interpret the small decode difference with
caution. WikiText-2 perplexity over 100 × 512 tokens was 18.9165 ± 0.34990
on CPU and 18.9162 ± 0.34990 with FreeANE (21,407 device submissions).
The eight-token greedy completion matched CPU. Linked and dynamic builds
each passed 116 F16 `MUL_MAT` cases with single-row offload forced.

### Earlier Asahi measurements

For the M1 prefill gap, see the [pp512 call traces and replay instructions](results/pp512/README.md).
They include the two adapter revisions, the effect of 32-row calls on macOS,
Apple MIL and tensor layouts, and decoded Asahi registers.

SmolLM2-135M-Instruct F16, 134,515,008 parameters, Asahi Linux `7.1.13+`,
base M1 T8103. Both rows used the same dynamic `llama-bench` build with four
threads pinned to CPUs 4-7 and `-fa 1`. The CPU directory excluded the FreeANE
plugin (`-dev none -ngl 0`); FreeANE used `-dev FreeANE -ngl 99`.
The default warm-up was enabled. CPU ran first, then FreeANE. The ratio uses
the two medians, with no discarded trials.

| Workload | Backend |  Trial 1 |  Trial 2 |  Trial 3 | Median tok/s | Relative to CPU |
| -------- | ------- | -------: | -------: | -------: | -----------: | --------------: |
| pp512    | CPU     |  206.174 |  175.851 |  180.274 |      180.274 |           1.00x |
| pp512    | FreeANE | 1259.380 | 1239.910 | 1255.370 |     1255.370 |           6.96x |
| tg128    | CPU     |   93.916 |   92.233 |   90.223 |       92.233 |           1.00x |
| tg128    | FreeANE |   66.574 |   64.314 |   65.381 |       65.381 |           0.71x |

The [saved samples and host readings](results/smollm2.json) are from the
2026-12-19 06:30 UTC paired run with llama.cpp `7c36cef95` and the optimized
Linux runtime (32-aligned pitches, vectorized scaling/unpacking, cached
bootstrap headers, and parallel double-buffered output readout for batched
calls). The same hardware plugins were used for the separate matrix sweep below.

One-minute load before CPU and FreeANE was 2.13 and 2.93 respectively. The
NAND sensor read 55.0 and 55.9 C. CPU and ANE temperatures were unavailable.
CPU prefill varied from 175.9 to 206.2 tokens/s. Treat the speedup as
specific to this shared, unpinned-clock run. It is not a regression threshold.

The separate `llama-simple` check compared the greedy completion after the same
32-token prompt. Both produced ` people to read.\n\nThe first` in eight tokens.
FreeANE reported 1,704 submissions. This checks one continuation, not general
model quality. The benchmark timing excludes this check.

### Updated NEON and hybrid decode results

On base M1 T8103, Asahi Linux 7.3.8+, SmolLM2-135M-Instruct F16, `reuse_bars=N`
and `poll_sleep_us=1`, the NEON tile path and lock-free hybrid decode updates
measured:

| Workload | Mode | Before | After | Change |
| -------- | ---- | -----: | ----: | -----: |
| pp512    | FreeANE 4T (`OMP_WAIT_POLICY=PASSIVE` / `ci_hardware.py`) | 2,379.17 tok/s | 2,573.83 tok/s (CV 0.2%) | +8.2% |
| pp512    | FreeANE 4T (`GOMP_SPINCOUNT=0`) | 2,495.87 tok/s | 2,581.54–2,722.07 tok/s | +3.4%–9.1% |
| tg128    | Pure ANE 1T QKV (`LLAMA_FREEANE_DECODE_QKV=1`) | 85.98 tok/s | 90.87 tok/s (median, 4 rounds) | +5.7% |
| tg128    | Hybrid 1T QKV (`LLAMA_FREEANE_SPLIT=auto`) | 99.15 tok/s | 140.07 tok/s (median, 4 rounds) | +41.3% |
| tg128    | CPU-only 4T reference (`decode_split.py`) | 108.32 tok/s | 94.74–108.32 tok/s | Hybrid ~1.30–1.48× CPU |

Prepared `ci-matmul` median latency at M=32 also fell: 576×576 from 46.63 to
42.66 µs (-8.5%), 576×1536 from 84.93 to 74.21 µs (-12.6%) and 1536×576 from
81.40 to 71.60 µs (-12.0%). The updated paths matched eight-token greedy output
across CPU, automatic, forced ANE, QKV and hybrid auto modes (3,999 ANE
submissions / 3,999 split projections). Four-chunk WikiText-2 perplexity was
17.8725 on CPU and 17.8712 on FreeANE.

### Reproduce

For a fresh comparison on an M1 with the module loaded, use the llama.cpp
`freeane-pr1` branch. Its default decode placement differs from the historical
run above.

```sh
bash scripts/ci_llamacpp.sh ~/llama.cpp
```

The script verifies the pinned [model](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/tree/9e6855bc4be717fca1ef21360a1db4b29d5c559a),
tests linked and dynamic backends, and writes `.ci/results/{CPU,FreeANE}.out`
and `.ci/results/host.log`. The committed JSON keeps the sample arrays and
relevant settings without local paths. The flags `-p 512 -n 128` produce two
separate benchmark rows.

## Prepared matrix multiplication

![Measured throughput versus logical arithmetic intensity](roofline-compare.png)

The refreshed [Asahi sweep](results/roofline-asahi-decode.csv) used FreeANE
`d928c20`, llama.cpp `012ae5e28` and Linux `7.3.8+`. The F16 adapter forced
ANE placement with `FREEANE_FORCE_MATMUL=1`. The CPU used four threads on
cores 4–7. Across 165 paired trials, maximum relative L2 error was 0.00031238.
The [host log](results/roofline-asahi-decode.log) records 14,050 submissions
and one-minute load of 3.49–4.10 at the endpoints. The macOS panel retains
the earlier measurements; the panels use different software revisions.

Median latency per call in microseconds (three trials of eight calls each):

| Projection (N × K) | CPU M=1 | ANE M=1 | CPU M=512 | ANE M=512 | Speedup M=512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q/O (576 × 576) | 34.22 | 58.96 | 5792.02 | 395.64 | 14.64× |
| K/V (192 × 576) | 25.15 | 37.09 | 1937.80 | 167.57 | 11.56× |
| FFN up/gate (1536 × 576) | 55.07 | 122.96 | 15285.27 | 991.09 | 15.42× |
| FFN down (576 × 1536) | 53.30 | 124.31 | 15359.52 | 988.81 | 15.53× |
| Vocabulary (49152 × 576) | 1388.79 | 4293.00 | 991705.64 | 31329.95 | 31.65× |

FreeANE peaked at 925.35 GFLOP/s on the 512-row vocabulary projection.
CPU peaked at 59.27 GFLOP/s. The CPU won all five single-row comparisons.

### Original Asahi and macOS sweeps

For `Y[M,N] = X[M,K] W[N,K]^T`, `X` and `Y` are FP32 and `W` is FP16.
The following are median microseconds per synchronous `ggml_backend_graph_compute`
call. Shorter is better. The [Asahi CSV](results/roofline.csv) and
[macOS CSV](results/roofline-macos.csv) each include all 165 paired trials
across 55 shapes.

Asahi Linux, CPUs 4–7:

| Projection  |     N |    K | CPU M=1 | ANE M=1 | CPU M=512 | ANE M=512 |
| ----------- | ----: | ---: | ------: | ------: | --------: | --------: |
| Q / O       |   576 |  576 |   33.66 |   66.04 |   5732.97 |   1032.55 |
| K / V       |   192 |  576 |   26.42 |   38.68 |   1940.30 |    641.30 |
| FFN up/gate |  1536 |  576 |   49.61 |  137.31 |  15232.61 |   2542.81 |
| FFN down    |   576 | 1536 |   53.95 |  130.11 |  15368.42 |   1575.42 |
| Vocabulary  | 49152 |  576 | 1320.48 | 4390.95 | 909880.07 |  80780.66 |

At M=512, FreeANE led on all five projections, reaching 575.06 GFLOP/s on
FFN down (9.76× faster than CPU) and 358.89 GFLOP/s on the vocabulary
projection (11.26× faster than CPU). CPU peaked at 59.48 GFLOP/s on FFN
up/gate. The vocabulary projection uses three 16,384-column stripes. Its
512-row point measures computing logits for every row; inference can request
fewer.

The same sweep on macOS 27.3 (Apple M1 MacBook Air, four threads on a shared,
unpinned-clock host) peaks at 1190.30 GFLOP/s for FreeANE and 131.45 GFLOP/s
for the CPU. CPU led all five single-row projections. At M=512 FreeANE led all
five: Q/O 6.12×, K/V 3.01×, FFN up/gate 8.95×, FFN down 9.21× and vocabulary
4.00×. The macOS ANE path pays a fixed cost per submission, so single rows lose
while 512 rows amortize it. The published vocabulary point (466 GFLOP/s)
predates the row cap described below.

For N > 16,384, macOS caps each submission at 128 rows. At N=49,152 and K=576,
512 input rows took 55–57 ms uncapped and 19.6–19.8 ms capped. These are
whole-call times. On macOS 27.3 the standalone probe found that compilation
failed at both 256 and 512 rows. The uncapped path can spend time attempting
those builds before falling back to 128. An earlier first-column mismatch
did not recur; its cause remains unknown. The [hardware test](../tests/matmul.cpp)
checks every output and four submissions per call across three runs.

Smaller projections benefit from larger programs. On 576×576, a 512-row call takes 2,531 µs
with 32-row programs, 1,738 with 64, 1,212 with 128, 853 with 256 and 635 with
512. A single row does not get cheaper with a smaller program: a 1-row program
dispatched at 189-261 µs versus 143-202 µs for the 32-row program, so the
narrow tier stays at 32 rows.

On Asahi Linux, 32 rows is the only validated pass size for our four-task
schedule. A 48-row program with four coefficient engines returned zeros for
rows 32–47 and corrupted earlier rows. With six engines, keeping eight
rows per engine, the submission did not complete: the driver timed out after
one second and the device then refused further work until reload.

For calls larger than one TileDMA batch (`M > 32`), FreeANE lazily repacks weights to the
single-task 16-engine KernelDMA schedule (`h13g::kernel`, BAR 3 weights)
which executes up to 512 rows in one submission while keeping each slice
strictly within the [safe `<= 40 KiB/engine` multi-row cap](m1-boundaries.md#dangerous-multi-row-kerneldma-tiling-width--1)
(exceeding it — e.g. `960×576` at `69.1 KiB/engine, W=128` — causes
`ETIMEDOUT` and wedges the ANE until reload/reboot). Single-row and narrow
calls (`M <= 32`) use the 4-task TileDMA path for contiguous output readout
and one submission per tile. See the [decode replay](decode.md).

Direct M1 measurements also localized the remaining Linux-vs-macOS gap to
uncached DMA output readout when the `ane` driver mapped GEM buffers with
`pgprot_writecombine` (`MT_NORMAL_NC`): Firestorm serializes non-cacheable
16-byte loads at ~0.23 GB/s per core (~0.88 GB/s across 4 P-cores under
`taskset -c 4-7`, ~1.70 GB/s across all 8 cores unpinned), setting a ~173 ms
floor across SmolLM2's 30 `pp512` layers (152 MiB of FP16 outputs). Mapping
coherent GEM buffers cacheable (`MT_NORMAL`, with `IOMMU_CACHE` and batched
DART TLB invalidations in `ane_driver`) raises CPU BO readout to ~46–55 GB/s
and brings prepared `M=512` KernelDMA projections up to ~1.0 TFLOP/s end-to-end.

### Asahi Linux versus macOS

Both hosts run the same 55-shape sweep, but the two backends schedule work
differently. The macOS adapter compiles a 32-row program for single rows and
steps up to 128, 256 and 512 rows as the call grows, subject to the width
cap. An offline H13 compile of a 512-row 1024×256 MIL program produced 1,024
single-task programs. That example does not reveal how macOS schedules the
measured projections internally. On Asahi
Linux in the original sweep, `h13g::linear` encodes one fixed 32-row pass, and each submission
blocks until the ANE completes. At 512 rows each tile streams its weights
16 times (48 submissions in total for the three vocabulary stripes).

| M | Asahi latency / macOS latency | Faster host |
| --: | --: | --- |
| 1 | 0.20-0.73 (median 0.45) | Asahi |
| 32 | 0.29-1.30 (median 0.64) | mixed |
| 128 | 0.82-2.94 (median 1.17) | mixed |
| 512 | 1.30-3.21 (median 2.08) | macOS |

Over the same rows the Asahi marginal cost is 3.0-6.1× the macOS slope on the
four small projections (1.2 versus 0.2 µs per row for 192×576, 1.9 versus
0.5 for 576×576, 2.9 versus 1.0 for 576×1536 and 4.8 versus 0.9 for
1536×576). The vocabulary stripe is bandwidth-bound on both hosts (151 versus
117 µs per row, 1.3×). The crossover near M=64–128 is consistent with
amortizing dispatch over more rows. The sweep cannot separate dispatch,
repeated weight reads, host copies and device execution.

### Asahi prefill plan

**Update:** the [matched Asahi comparison](results/pp512/asahi/README.md)
measured 2,466 tok/s with the optional llama.cpp changes. The earlier
measurements below explain why we targeted CPU attention and FFN copies.

The [SmolLM2 medians](../README.md#llamacpp-inference) put macOS ahead on
`pp512` (2,539 vs 1,255 tok/s) and Asahi ahead on `tg128` (65.4 vs 30.7
tok/s). Both lose to their local CPU on decode. These are separate host
runs with unpinned clocks. Use prefill as the target and decode as a
regression check.

The [large-weight slowdown](m1-weight-timing.md) cannot explain this gap.
Increasing M repeats work without enlarging a weight tile. FFN down at
M=512 took 1,575 µs on Asahi versus 761 µs on macOS with just
`2 × 576 × 1536 = 1.6875 MiB` of weights. Even the 54 MiB vocabulary
matrix is three 18 MiB stripes on Asahi.

The original sweep cannot isolate dispatch: compute and DMA can overlap and
1,084 GFLOP/s was measured at the TileDMA bandwidth roof. Compare the
[matched adapter traces](results/pp512/README.md) before attributing the gap.

The experimental `chain_probe` decodes 2, 8 and 16 passes in CI. A two-pass
submission with duplicate task IDs caused a DART fault and wedged the device.
The corrected IDs and dependencies have only been checked offline. All passes
reuse the same buffers, so `--submit` cannot verify distinct batches.

#### KernelDMA + cached BO results and future optimizations

Switching multi-row calls (`M > 32`) to the single-task 16-engine KernelDMA
schedule (`h13g::kernel`, BAR 3 weights, `<= 40 KiB/engine` safe slice cap,
single-BO double-buffering via `dst[1]` offset, row-outer NEON unpack) and
fixing `ane_driver` to map coherent GEM BOs cacheable (`MT_NORMAL`,
`IOMMU_CACHE`, cached `sg_table`, batched DART TLB invalidations) raised CPU
BO readout from ~0.23 GB/s/core to ~46–55 GB/s and closed the matmul gap to
macOS (base M1 T8103, `taskset -c 4-7`, `-t 4 -fa 1`):

| Projection (`M=512`) | Old Asahi | macOS 27.3 | KernelDMA + cached BO |
| --- | ---: | ---: | ---: |
| Q / O (`576×576`) | 1,032.6 µs | 447.3 µs | **369.5 µs** (920 GFLOP/s) |
| K / V (`192×576`) | 641.3 µs | 308.3 µs | **161.2 µs** (703 GFLOP/s) |
| QKV (`960×576`) | ~1,700 µs | ~1,063 µs | **601.7 µs** (941 GFLOP/s) |
| FFN up/gate (`1536×576`) | 2,542.8 µs | 791.5 µs | **907.2 µs** (999 GFLOP/s) |
| FFN down (`576×1536`) | 1,575.4 µs | 761.1 µs | **923.5 µs** (981 GFLOP/s) |
| Vocab tile (`16384×576`) | 26,927 µs | 20,735 µs | **9,593 µs** (1,007 GFLOP/s) |

On SmolLM2-135M-Instruct F16 (`ci_hardware.py`, alternated against CPU, host
load 2.59–3.64), `pp512` increased from **1,255.4** to **1,970.4 tok/s**
(CV 1.4%, **9.77×** CPU; up to **1,981.6 tok/s** standalone) while `tg128`
measured **66.1–78.8 tok/s** (2.2×–2.6× faster than macOS's 30.7 tok/s).
Per-split timing of `ggml_backend_graph_compute_async` on `pp512` (~257–260 ms
vs macOS ~201.6 ms) shows:

- `freeane_run` (30 layers + `lm_head`): **~112 ms** (raw ANE `ioctl` ~101 ms;
  on par with macOS's ~117 ms ANE share).
- `ggml-freeane` `ctx->scratch` copy-back: **~14 ms** (single-threaded copies
  of fused `Gate+Up` 6 MiB/layer and `K+V` 768 KiB/layer).
- `llama.cpp` CPU backend: **~116 ms** (`96.6 ms` `FLASH_ATTN_EXT`,
  `12.1 ms` `ADD+RMS_NORM+MUL`, `4.8 ms` `GLU`, `2.7 ms` `ROPE`).

Note that `llama.cpp`'s `FLASH_ATTN_EXT` uses pure NEON `simd_gemm` on both
hosts rather than Apple AMX; the remaining CPU-side gap versus macOS comes
from `GGML_USE_ACCELERATE` (`vDSP` vector routines for add/scale/norm/max/sum),
sustained P-core clocks under load, and `libgomp` vs `copy_pool` thread
contention on 4 pinned P-cores.

Future optimizations to close the remaining gap:

1. **Eliminate `ggml-freeane` scratch copy-back (~14 ms)**: write fused outputs
   directly into target tensors (scatter API) or avoid fusing `Gate+Up` on
   Linux where separate `Gate` (3 slices) and `Up` (3 slices) issue the same
   6 KernelDMA submissions without the 6 MiB/layer scratch copy.
2. **Offload non-matmul ops / block fusion**: fuse FFN (`gate`, `up`, `SiLU`,
   multiply, `down`) or attention blocks onto the ANE so `GLU` (~5 ms) and
   `FLASH_ATTN_EXT` (~97 ms on CPU) shrink, or accelerate `FLASH_ATTN_EXT` via
   FP16/NEON tuning (or AMX if ever supported on Linux).
3. **Avoid `copy_pool` vs `libgomp` contention (~10–14 ms)**: coordinate host
   pack/unpack threads with `llama.cpp`'s threadpool (or place background
   unpack helpers on E-cores when unpinned) so `copy_pool` does not preempt
   spinning OpenMP workers on CPUs 4–7.
4. **Driver completion wait (~4–5 ms)**: replace fixed `poll_sleep_us=1`
   (`usleep_range`) in `ane_tm.c` with a brief spin-then-sleep or IRQ-driven
   completion path across the ~363 prefill submissions.
5. **Multi-slice KernelDMA chaining (modest, < 1–3 ms)**: link consecutive
   `h13g::kernel` slices with `dst[1]` offsets into a single submission once
   hardware chain recovery is qualified; raw `ioctl` is already within ~4–8% of
   M1 silicon peak and overlapped unpack hides slices `0..N-2`.

### M1 macOS follow-up

The private macOS programs pack SmolLM2's FP16 projections
(the three shapes below plus the 192-output key/value projection)
into `[K,N]` once at bind time and uses `transpose_y=false`. This moves
work out of repeated calls, at the cost of a more expensive prepare. Each
row tier packs its own weights. Other shapes keep `[N,K]` weights. Inputs
and outputs are converted directly in the locked IOSurfaces.
On an M1 running macOS 27.3.1,
three-trial prepared medians in µs/call were:

| M×N×K | Original private | Packed private | Core ML (CPU plan) |
|---|---:|---:|---:|
| 32×576×576 | 142.39 | 128.83 | 113.89 |
| 32×1536×576 | 270.27 | 167.97 | 151.44 |
| 32×576×1536 | 198.85 | 172.93 | 162.88 |

These are separate runs, not guaranteed speedups. A timing probe after
packing attributed 128–164 µs per call to synchronous evaluation alone.
QoS 21, 25 and 33 showed no consistent advantage in the original path.
Core ML preferred CPU for these shapes and ANE for all three 512-row
shapes. The private path had lower latency for each 512-row shape and
led SmolLM2 forced prefill/decode at 2,453.14/29.36 tokens/s. Run
`python3 scripts/ci_apple.py` after hardware integration to reproduce.

The GGML adapter offloads `MUL_MAT` only. Decode still pays for a 32-row
program and a synchronous dispatch per submission. The
[dispatch probe](../scripts/macos_dispatch_probe.mm) obtains `_ANEModel`
and `_ANEClient` via `model` and `sharedConnection` on `_ANEInMemoryModel`.
With the same request, alternating order and exact output checks, median
wrapper/direct times were 133.4/134.7 µs (576×576) and 259.5/260.7 µs
(1536×576) at 32 rows. The wrapper stays in use. Rerun the probe after
framework changes; the two larger vocabulary tiers are diagnostic only.

### macOS experiments and scope

- **Fused blocks**: the macOS FFN API, probe and adapter experiment live
  on `fea/swiglu` in FreeANE and `freeane-fea/swiglu` in llama.cpp. The matmul adapter leaves GLU
  to another backend.
- **Entitlement-gated paths**: `_ANEChainingRequest` and `_ANESharedEvents`
  return error 15 without `com.apple.aned.private.allow`.
- **Baked FP16 weights**: at 49,152×576 and 32 rows, the probe measured
  1,372-1,393 us (40.6-41.3 GB/s) for baked constants against 1,519-1,522 us
  (37.2-37.3 GB/s) through the runtime surface. An earlier runtime reading of
  3,988 us was an outlier. [scripts/macos_constant_probe.mm](../scripts/macos_constant_probe.mm)
  reproduces it; the gain is too small to justify a separate compile per
  weight and row tier.
- **Compressed weights** are outside the FP16 runtime scope. The standalone
  [int4 probe](../scripts/macos_int4_probe.mm) timed synthetic inputs;
  it did not measure model accuracy or end-to-end throughput.

### Asahi sweep methodology

At M=1 the driver still processes a 32-row tile, though N and K now pad only
to multiples of 32 instead of 768. Only one output row is useful.
At M=512 all 16 row batches are full, and batched calls overlap parallel host readout
of the previous uncached DMA output buffer with the next ANE submission. This
helps explain the direction of the model results, but the sweep does not
isolate submission, padding or memory costs. The synthetic benchmark uses
writable weights, so FreeANE also checks cached weight snapshots on reuse.
Read-only file-backed model weights can avoid that comparison.

The CPU uses a persistent four-thread pool. Each graph gets one untimed call
to prepare weights and compare results. Each trial averages eight calls;
the first backend alternates between trials. The maximum relative L2 error
against GGML CPU was 0.00031238 (limit 0.01). The [run log](results/roofline-host.log)
records 6,650 submissions, load 2.12 to 4.05 and NAND temperatures 53.3 to
57.8 C. The sweep ran separately from the model benchmark on the shared host.

The chart counts one multiply and one add as two useful operations:

```text
F = 2 M N K
B = 4 M K + 2 N K + 4 M N
intensity = F / B
rate = F / (1000 * median_microseconds)     # GFLOP/s
empirical roof(I) = min(max(rate), I * max(rate / intensity))
```

Each backend's roof uses maxima over its own **shape medians**. The slope
counts each logical tensor once. It excludes padding, cache comparisons,
scratch space and repeated reads of the weights. It is not a memory counter.
The curves summarize observed points and cannot predict performance outside
this sweep. FreeRKNPU's FP16 activation byte count does not apply here.

### Regenerate the sweep and chart

Run the integration command above first. Use a fresh output directory to
preserve the published data. Record host load and available sensors before
and after the run. Keep other ANE clients closed.

```sh
bin="$PWD/.ci/dl/bin"
c++ -O3 -std=c++17 -I"$HOME/llama.cpp/ggml/include" scripts/roofline.cpp \
    -L"$bin" -Wl,-rpath,"$bin" -lggml -lggml-base -o .ci/roofline
FREEANE_FORCE_MATMUL=1 OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 .ci/roofline "$bin" > .ci/results/roofline.csv
uv run --no-project --with matplotlib==3.11.2 python scripts/plot_roofline.py \
    .ci/results/roofline.png Asahi=.ci/results/roofline.csv macOS=.ci/results/roofline-macos.csv
```

Omit `taskset` on macOS. To redraw only the published chart, pass
`'Asahi Linux=docs/results/roofline-asahi-decode.csv'` and
`'macOS (prior run)=docs/results/roofline-macos.csv'` as inputs.
Matplotlib is needed only to plot. The sweep uses the hardware plugins directly.

## M1 characterization and engineering decisions

The measurements below characterize the base M1 (T8103, Asahi Linux `7.1.13+`,
`schedutil` governor at 2,064 MHz E-cores / 2,988 MHz P-cores, pinned to
CPUs 4–7).

### Single-tile ANE vs tiled ANE, trial alternation and variance

[scripts/ci_hardware.py](../scripts/ci_hardware.py) now alternates CPU and
FreeANE trials across rounds (`-r 1` per round), records `cpufreq` governors
and frequencies alongside `hwmon` thermal sensors and `loadavg`, and reports
per-runner coefficient of variation (CV%).

To isolate the 3-tile vocabulary projection (`49152×576`), we ran a 3-way
alternated SmolLM2 benchmark on the same dynamic build (`taskset -c 4-7`,
`-fa 1`) comparing CPU (`-dev none -ngl 0`), single-tile FreeANE
(`-dev FreeANE -ngl 99 -ot output.weight=CPU`), and tiled FreeANE
(`-dev FreeANE -ngl 99`). During that run the shared host experienced heavy
background contention (1-minute load `11.97–16.03`, NAND `62.0–64.4 C`),
demonstrating runner variance directly:

| Backend | `pp512` median (CV) | `pp512` / CPU | `tg128` median (CV) | `tg128` / CPU |
| --- | ---: | ---: | ---: | ---: |
| CPU | 34.904 tok/s (25.6%) | 1.00× | 1.225 tok/s (4.3%) | 1.00× |
| FreeANE single-tile (`output.weight=CPU`) | 148.169 tok/s (26.5%) | 4.24× | 1.288 tok/s (27.4%) | 1.05× |
| FreeANE tiled (with vocabulary) | 156.482 tok/s (21.8%) | 4.48× | 1.122 tok/s (18.4%) | 0.92× |

On `pp512`, single-tile and tiled FreeANE perform comparably because prefill
evaluates the vocabulary projection only for the final token. On `tg128`,
keeping `output.weight` on CPU avoids three `16384×576` ANE submissions per
token, matching the `M=1` roofline (`1.32 ms` CPU vs `4.39 ms` ANE).

**Variance and regression threshold policy:** Under quiet host conditions
(`load 2.1–2.9`, [smollm2.json](results/smollm2.json)), FreeANE CV was **0.8%**
on `pp512` and **1.7%** on `tg128`. Under shared-host contention (`load 11–16`),
absolute throughput dropped 10×–75× and CV rose to 18%–57%. Do not enforce an
absolute tok/s regression threshold on a shared runner; gate only on alternated
ANE/CPU ratios collected at low host load (`1-min load < 3`) with a ≥15% margin.

### One-shot vs prepared latency

Five trials per shape on base M1 (shared host, 1-minute load `11.1`, comparing
`freeane_prepare`, prepared `freeane_run`, and one-shot `freeane_matmul`):

| Shape | M | `freeane_prepare` (µs) | Prepared `freeane_run` (µs) | One-shot `freeane_matmul` (µs) | One-shot / Prepared |
| --- | --: | ---: | ---: | ---: | ---: |
| Q/O (`576×576`) | 1 | 635.2 | 78.3 | 960.9 | 12.27× |
| K/V (`192×576`) | 1 | 234.4 | 54.9 | 356.7 | 6.49× |
| FFN up/gate (`1536×576`) | 1 | 3,254.2 | 128.5 | 3,847.0 | 29.94× |
| FFN down (`576×1536`) | 1 | 5,087.9 | 113.7 | 5,638.4 | 49.60× |
| Vocabulary (`49152×576`) | 1 | 115,002.9 | 2,888.8 | 125,047.0 | 43.29× |
| Vocabulary (`49152×576`) | 512 | 115,002.9 | 397,824.4 | 523,838.5 | 1.32× |

At `M=1`, BO allocation and weight transposition dominate one-shot calls
(6.5×–49.6× slower than prepared runs). Repeated inference should always reuse
prepared plans.

### 32-row padding cost and smaller schedules

- **4-task TileDMA row sweep:** Probing `rows = 4, 8, 16, 32, 64` in
  `h13g::linear` (with `OCGSize` codes `0..3` for `R=16`) showed that only
  `rows = 32` is bit-exact across all rows (`R=1, E=1` faults). Even on raw
  `ioctl` latency, `R=4` and `R=8` were within ~7% of `R=32` (`16384×576`:
  601–611 µs vs 647 µs) because `M=1` is dominated by ~33 µs dispatch overhead
  and weight reads rather than compute.
- **1-task KernelDMA (`rows = 1`, 16 engines) vs 4-task TileDMA (`rows = 32`, 4 engines):**
  Warm median `ioctl` times across SmolLM2 shapes:

| Shape | 1-task KernelDMA (`R=1`) | 4-task TileDMA (`R=32`) |
| --- | ---: | ---: |
| `192×576` | 43.00 µs | 50.42 µs |
| `576×576` | 57.59 µs | 68.80 µs |
| `1536×576` | 103.84 µs | 100.22 µs |
| `576×1536` | 102.55 µs | 103.09 µs |
| `16384×576` | 795.02 µs | 651.84 µs |

Summed over one SmolLM2 decode token (60 Q/O + 60 K/V + 60 up/gate + 30 down +
3 vocabulary tiles), 1-task KernelDMA totals **17.73 ms** vs **18.21 ms** for
4-task TileDMA (**2.6% difference**, with 4-task **1.22× faster** on the
vocabulary tiles) while KernelDMA would require a second 16-engine interleaved
weight copy (2× RAM). FreeANE retains the unified 4-task `R=32` schedule.

### SRAM capacity, bank conflicts, strides and engine utilization

- **Large weight buffers:** Throughput fell as individual padded FP16 tiles
  grew beyond 64 MiB. The [matched sweep](m1-weight-timing.md#matched-boundary-timing)
  first resolved a clear penalty at 68 MiB. The exact onset remains open.

| `K` | `N` | L2 est. | Weight BO | Median µs | Weight GB/s | GFLOP/s |
| --: | --: | ------: | --------: | --------: | ----------: | ------: |
| 2,048 | 16,384 | 1,568 KiB | 64.0 MiB | 2,017.18 | **33.27** | 1,064.6 |
| 3,072 | 10,240 | 1,428 KiB | 60.0 MiB | 1,877.13 | **33.52** | 1,072.5 |
| 3,072 | 11,264 | 1,494 KiB | 66.0 MiB | 2,418.76 | **28.61** | 915.6 |
| 3,072 | 12,288 | 1,560 KiB | 72.0 MiB | 4,509.74 | **16.74** | 535.7 |
| 4,096 | 8,192 | 1,552 KiB | 64.0 MiB | 1,980.97 | **33.88** | 1,084.1 |
| 4,096 | 8,704 | 1,585 KiB | 68.0 MiB | 3,235.04 | **22.04** | 705.3 |
| 4,096 | 9,216 | 1,618 KiB | 72.0 MiB | 4,888.52 | **15.44** | 494.2 |

  `freeane_prepare` now caps tile width `tile_n` (rounded down to 32) so each
  tile's padded weight buffer stays ≤ 64 MiB (`8,192` wide at `K=4096`,
  `10,912` at `K=3072`, unchanged `16,384` for `K ≤ 2048`). SmolLM2's largest
  tile (`16384×576`, `18.0 MiB`) is unaffected.
- **Bank conflicts:** Sweeping power-of-2 vs +32 non-power-of-2 `N`
  (`512/544`, `1024/1056`, `2048/2080`, `4096/4128`, `8192/8224` at `K=1024`)
  showed no measurable bank-conflict penalty in this range (`4096`: 303.0 µs vs
  `4128`: 302.9 µs; `8192`: 555.3 µs vs `8224`: 553.3 µs).
- **Engine utilization:** Large tiles (`4096×4096`, `8192×4096`) reach
  **1,048–1,084 GFLOP/s** at **32.8–33.9 GB/s** weight bandwidth — matching the
  32 FLOP/byte memory roof (`32 × 33.86 = 1,083.5 GFLOP/s`), ~10% of the
  11 TFLOPS compute peak and ~82% of ANE DRAM bandwidth.
- **L2 strides and slices:** Increasing `inL2` from 1024 to 2048 (`93.6` vs
  `92.9 µs`) or `matL2` from 256 to 512 (`102.8` vs `102.4 µs`) changed latency
  by <1% while shrinking `inL2` to 128 or raising coefficient slices `E` from 4
  to 8 faulted. The fixed `inL2=1024`, `matL2=256`, `E=4` schedule is retained;
  host-side DMA overlap is implemented via double-buffered output BOs and a
  preemption-resilient `copy_pool`.

### Packed input reuse across N tiles and K-accumulation accuracy

- **N-tile input reuse (`49152×576`, 3 tiles):** With vectorized `scale_row`,
  redundant input packing for tiles 1–2 costs **1.32 µs at M=1** (0.045% of
  runtime), **37.87 µs at M=32** (0.225%), and **610.15 µs at M=512** (<0.8% of
  the 80.8 ms low-load roofline time). Switching to batch-outer order to share
  `d->input.data` would thrash 56 MiB of weights out of SLC and force a shared
  conservative scale across N tiles. Tile-outer per-tile scaling is retained.
- **K-accumulation (`M=32, N=576`, 16× scale drop after K=4096):**

| K (chunks) | Host FP32 relative L2 | Simulated on-device FP16 relative L2 |
| --- | ---: | ---: |
| 4,096 (1) | 0.000277 | 0.000277 |
| 8,192 (2) | 0.000273 | 0.000343 |
| 16,384 (4) | 0.000277 | 0.000454 |

Host FP32 K-accumulation preserves flat accuracy across chunks while adding
only ~36 KiB/chunk of output readout (overlapped behind ~600 µs `ioctl`).
On-device FP16 accumulation degrades accuracy under varying chunk magnitudes
and is not adopted.
