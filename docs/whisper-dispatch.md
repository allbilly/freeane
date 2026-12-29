# Whisper dispatch compatibility

The existing [whisper.cpp PR 3905](https://github.com/ggml-org/whisper.cpp/pull/3905)
loader resolves five synchronous program symbols from `ANEFORGE_DYLIB`.
FreeANE implements those calls for Whisper only, with complete FP16 ports.
It does not need ANEForge installed at inference. Use stock whisper.cpp on
macOS. On ARM64 Linux apply `scripts/whisper-linux.patch` to enable the
same runtime loader and link libdl. This patch targets `c331e9ca`, and
does not introduce FreeANE-specific source dependencies.

| Library | macOS | Base M1 Asahi |
|---|---|---|
| `freeane-whisper` | Complete weighted MIL compiled by Apple | One native submission of an HWX-derived replay plan |
| `freeane-whisper-native` | FreeANE MIL segments or linear kernels + host | Independently generated H13G register packets + host |

Neither library runs the decoder. Use only trusted matching model and
bundle pairs. The stock loader cannot tell the library the decoder model
dimensions, and ignores the dispatch return codes after initialization.
An incorrect bundle can overrun the caller's output allocation. Do not use
reduced audio contexts or pass arbitrary bundles. Inspect completion counts.
The tested inputs are 80 mel channels and 3000 frames. Models supported by
geometry: tiny, base and small. Small was not tested here.

## No HWX or external ANE source

On the **base Apple M1** running macOS, the native library defaults to
`blocks` for F16 tiny.en and base.en, identified by the GGML header.
Existing indices work unchanged. If a segment fails to compile or bind
at startup, FreeANE releases the partial set and retries with host attention.
On T8103 Linux, `scripts/build_fused.sh .ci/whisper native` enables
`FREEANE_H13G_SEGMENTS`. With the default fitted GELU table, this build
selects hybrid attention for the F16 tiny.en GGML header. Other Linux
models and builds without segments retain host attention. Set
`FREEANE_NATIVE_GRAPH=0` to force host attention on either platform.

The host attention path uses the existing linear generator for both convolution
window projections, packed QKV, attention output and FFN projections. Host
code runs tiled attention, LayerNorm, GELU and residuals. Tiny on Asahi uses
12-query FP32 NEON tiles; other paths use 100-query BLAS tiles. This
uses separate programs for each projection. On macOS the native path tries
3000 rows for the first convolution and 1500 for subsequent projections.
This yields 18 submissions for tiny and 26 for base when all programs bind.
If a window program cannot bind, the projection uses the standard row tiers.
The public matmul API retains its existing batch limits. Both ARM64 paths
use FP32 NEON for shifted softmax exponentials with a lower clamp of -87.
Linux ARM64 also uses NEON for LayerNorm reductions and tanh-based GELU.
The encoder reuses intermediate buffers across blocks within one invocation.
On Linux install OpenBLAS development files
and use an M1 Asahi machine with the ANE driver. Python and NumPy are
needed for the index, Linux register generation and validation scripts.

```sh
git clone https://github.com/ggml-org/whisper.cpp .ci/whisper
git -C .ci/whisper checkout c331e9ca30b539cb5104150cabd654b6d6cd011c
ext=dylib
if [ "$(uname)" = Linux ]; then
    git -C .ci/whisper apply "$PWD/scripts/whisper-linux.patch"
    ext=so
fi
cmake -S . -B .ci/runtime -DCMAKE_BUILD_TYPE=Release -DFREEANE_WHISPER_NATIVE=ON
cmake --build .ci/runtime -j4
cmake -S .ci/whisper -B .ci/cli -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build .ci/cli --target whisper-cli -j4
python3 scripts/prepare_native.py "$MODEL" .ci/native-bundle
export ANEFORGE_ENCODER="$PWD/.ci/native-bundle"
export ANEFORGE_DYLIB="$PWD/.ci/runtime/libfreeane-whisper-native.$ext"
.ci/runtime/test-dispatch "$ANEFORGE_DYLIB" "$ANEFORGE_ENCODER"
.ci/cli/bin/whisper-cli -ng -t 4 -l en -m "$MODEL" -f .ci/whisper/samples/jfk.wav
```

`MODEL` must point to the original unquantized F16 GGML checkpoint. The
index references its bytes through a symlink. Recreate the directory after
changing models. No additional copy of the checkpoint is made.

### Optional Asahi CPU dot product

For a separate private whisper.cpp checkout with the Linux integration
already applied, run from the FreeANE root:

```sh
patch -d .ci/whisper -p1 < scripts/whisper-neon-dot.patch
bash scripts/build_fused.sh .ci/whisper native
```

This changes ggml's mixed FP16 × FP32 CPU dot product throughout that
build. It widens weights in NEON registers, preserving the 64-element
reduction order and generic tail. The default build skips this patch.

On M1 Asahi with F16 Tiny.en, hybrid encoder and cores 4–7, the four
JFK rounds below used two warmups and five timed windows each (medians
in ms). Only the CPU plugin changed.

| Plugin | Encode | Decode | Wall |
|---|---:|---:|---:|
| Stock | 64.19 | 63.97 | 150.547 |
| NEON | 63.75 | 58.73 | 141.877 |
| NEON | 63.54 | 58.46 | 141.321 |
| Stock | 63.64 | 64.01 | 148.256 |

All 80 captured JFK, prefix and repeat raw logit vectors were byte-identical
between plugins. Other models and architectures were not qualified.

### Asahi host profiling

The host path uses four workers. With pthread OpenBLAS, set
`OPENBLAS_NUM_THREADS=1` to avoid nested BLAS teams. On base M1, synthetic
tiny.en inputs pinned to CPUs 4–7 gave the following CPU-only medians:

| Work per window | Original | NEON |
|---|---:|---:|
| Four attention calls (10 trials, alternating order) | 93.83 ms | 55.28 ms |
| Six bias + GELU calls (9 trials) | 9.49 ms | 7.16 ms |

The attention check reused a normal random QKV tensor (seed 42), with
maximum absolute output difference 3.43e-7. These timings exclude projections,
the decoder and driver. End-to-end accuracy and timing require a fresh
hardware run. Compare the same encoder timer, host attention mode, greedy
decoding, warmups and thread settings on both systems.

For a diagnostic Linux build add `-DFREEANE_KDM_PROFILE=ON` alongside
`-DFREEANE_WHISPER_NATIVE=ON`. Each successful KernelDMA tile logs its
padded dimensions, submission count, total elapsed time, packing time,
synchronous ioctl time and time waiting for unpack workers. Unpacking
overlaps other work; wait time only measures the exposed delay. The ioctl
includes device execution. The native library also reports encoder body and
host attention times. Reporting is compiled out by default.

### M1 Asahi Tiny.en validation

The [hybrid capture](results/whisper-asahi-tiny-hybrid.csv) uses the native
build below. The first attention block uses packed NEON; blocks 1–3 use
register attention and blocks 2–3 use register FFNs (zero-based). The
decoder is unchanged. No inference-time search is performed.

| F16 Tiny.en, JFK, four performance cores | Encode ms | Wall ms | Submissions/window |
|---|---:|---:|---:|
| CPU + BLAS paired with automatic | 193.81 | 271.92 | 0 |
| Automatic hybrid | 66.66 | 150.63 | 113 |

The CPU paired baseline was measured in the same run but is not recorded
in the linked CSV (its `mode` values are only `auto`, `host` and
`hybrid`); the three FreeANE rows are CSV medians over warm windows.
| Explicit `register-hybrid` | 67.56 | 156.32 | 113 |
| Forced host attention | 111.81 | 202.36 | 96 |

Each mode ran separately against CPU in reversed order, with two warmups and
five timed windows per round. CPU load varied between modes. The hybrid
completed 21 attention and 14 FFN blocks in each seven-window round. JFK,
prefix and repeat passed the strict 0.5% logit gate (maxima 0.1630%,
0.2098%, 0.3326%). These clips guided path selection and do not establish
general WER. For the host-only measurements below, pass `--host-attention`
alongside `--native`.

For the pinned Linux-patched whisper.cpp tree and index above, use serial
OpenBLAS for FreeANE and optionally a separate OpenMP OpenBLAS library
for ggml. The latter speeds up the CPU cross-attention K/V projections
included in whisper.cpp's encode timer. On Fedora with both variants:

```sh
export FREEANE_WHISPER_BLAS=/usr/lib64/libopenblaso.so
bash scripts/build_fused.sh .ci/whisper native
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
taskset -c 4-7 python3 scripts/ci_fused.py \
    --binary .ci/fused-w/bin/fused-bench --audio .ci/whisper/samples/jfk.wav \
    --model "$MODEL" --encoder .ci/native-bundle \
    --dispatch .ci/fused-install/lib/libfreeane-whisper-native.so \
    --blas .ci/fused-plugins/bin/libggml-blas.so --native --strict
```

Base M1, Linux 7.3.8+, F16 Tiny.en, greedy JFK, four performance cores,
OpenBLAS 0.3.29. Two rounds with reversed CPU/native order, two warmups
and five timed windows per round. The benchmark linked against the same
whisper.cpp libraries for all three rows and loaded the ggml OpenMP BLAS
plugin separately. Times in ms; initialization excluded.

| Path | Encode | `whisper_full` |
|---|---:|---:|
| CPU + BLAS (paired with updated native) | 193.88 | 272.59 |
| Native at `5880387` + BLAS | 180.86 | 270.45 |
| Native with ARM64 host optimizations + BLAS | 120.81 | 205.20 |

Updated native passed the strict 0.5% logit gate on JFK, prefix and repeat
(25/8/47 vectors; maxima 0.1224%/0.2167%/0.3308%). With no ggml BLAS
plugin, the updated path measured 169.64 ms encode and 258.46 ms wall.
One separate pre-packing profiled CLI run recorded 31.58 ms across 18
projections, including 23.03 ms in 120 synchronous ioctls (the packed
path below reduces this to 96 submissions). These are host-attention
results only; the full `registers` mode remains unqualified — the
hybrid path (register attention blocks 1–3, register FFN blocks 2–3)
passes `--strict`, see the hybrid capture above.

### Matched host-attention profiles

The [packed Tiny profile](results/whisper-asahi-tiny-packed.csv) uses
12×8 FP32 products for both attention multiplies. Each worker repacks K and
V once on entering a head. The last four padded keys are excluded from
softmax and AV. The 1500-row QKV and FFN expansion projections each use
three row tiles and two balanced output slices per tile. This reduces
submissions from 120 to 96 per window with the same single-task KernelDMA
commands and [safety limits](m1-boundaries.md#dangerous-multi-row-kerneldma-tiling-width--1).
The decoder and public matmul scheduling are unchanged.

Uninstrumented rerun using the protocol above, rebuilding `c04ef23` as the
control and using the same ggml OpenMP BLAS plugin for both:

| Tiny.en | Encode ms | Wall ms | Device submissions/window |
|---|---:|---:|---:|
| `c04ef23` | 119.41 | 204.14 | 120 |
| Packed attention and balanced slices | 110.75 | 195.07 | 96 |
| CPU paired with packed | 198.35 | 276.79 | 0 |

All 80 vectors passed with matching token histories (JFK/prefix/repeat
maximum NRMSE 0.1134%/0.2603%/0.2790%). Enabling OpenMP additionally
for ggml BLAS input conversion showed no clear encode benefit in a separate
trial (110.03 ms versus 109.90 ms), so the plugin build remains unchanged.

In the packed diagnostic run, body time was 102.85 ms, including
62.84 ms attention and 28.25 ms projections (22.26 ms in ioctls).
The enclosing encode timer was 117.56 ms. With the new attention
kernel alone, the profiled projection calls took 28.60 ms, so reducing
submission count has a small impact on elapsed time here. The optional
register attention and FFN chains were not enabled in these measurements.

#### Earlier BLAS attention profiles

The [Asahi BLAS profile](results/whisper-asahi-tiny-host-neon.csv) includes all
14 windows, including two warmups per round. Same Tiny.en protocol as above,
OpenMP passive waiting, CPU 4–7. The [earlier capture](results/whisper-asahi-tiny-host.csv)
uses a single NEON max accumulator; the updated code uses three. A first
attempt with high background load (156.17 ms median encode) was repeated.
CPU scheduling varied between captures. Use the per-window data to diagnose
costs; the difference between the two captures cannot isolate the change.

| Updated Asahi stage (ms) | Median | p90 |
|---|---:|---:|
| `whisper_full` | 211.32 | 214.23 |
| whisper.cpp encode | 126.73 | 129.99 |
| FreeANE encoder body | 112.03 | 114.33 |
| Host attention | 71.98 | 74.19 |
| QKᵀ / softmax / AV (worker means) | 28.08 / 9.50 / 28.13 | 28.85 / 9.56 / 28.60 |
| 18 projection calls | 28.79 | 28.93 |
| ↳ 120 synchronous ioctls | 23.13 | 23.24 |
| ↳ packing / exposed unpack wait | 4.85 / 0.55 | 4.95 / 0.57 |
| GELU including bias | 4.75 | 5.34 |
| Other bias and residuals | 1.30 | 1.41 |
| LayerNorm | 2.23 | 2.31 |
| Other encoder body work | 2.41 | 2.48 |
| Encode outside FreeANE body | 14.64 | 15.01 |
| Wall outside encode | 84.09 | 84.80 |

All durations are elapsed ms. `linear_MxKxN` sums calls for the same logical
shape. `*_avg` sums the mean of four workers per block; it excludes barriers
and cannot be added to the enclosing attention time. `outside_body` includes
the ABI, CPU cross-K/V and other whisper.cpp encode work. `outside_encode`
includes mel, decoding and sampling. Residuals are computed per window,
then summarized independently. p90 uses nearest rank on ten warm windows.
The uninstrumented control measured 119.48 ms encode, 203.55 ms wall, with
all 80 logit checks passing (maximum NRMSE 0.3308%). Keep timings with
profiling enabled separate from the uninstrumented comparison.

For macOS, use the pinned stock whisper.cpp source and the same F16 model.
Build the native library separately from the benchmark. The `dispatch`
build below supplies `fused-bench` and the Accelerate plugin. Force host
attention because M1 macOS otherwise selects segments. For Linux use the
patched checkout, `native` build above, `.so`, and add `-DFREEANE_KDM_PROFILE=ON`
to the profile build. Keep each platform's logs before repeating the run.

```sh
# M1 macOS, from the FreeANE root
bash scripts/build_fused.sh .ci/whisper dispatch
cmake -S . -B .ci/host-profile -DCMAKE_BUILD_TYPE=Release \
    -DFREEANE_WHISPER_NATIVE=ON -DFREEANE_WHISPER_PROFILE=ON
cmake --build .ci/host-profile --target freeane-whisper-native -j4
python3 scripts/prepare_native.py "$MODEL" .ci/profile-index
python3 scripts/ci_fused.py --binary .ci/fused-w/bin/fused-bench \
    --audio .ci/whisper/samples/jfk.wav --model "$MODEL" \
    --encoder .ci/profile-index --native --host-attention --strict \
    --dispatch .ci/host-profile/libfreeane-whisper-native.dylib \
    --blas .ci/fused-plugins/bin/libggml-blas.so
stem=$(basename "$MODEL" .bin)
python3 scripts/whisper_profile.py ".ci/results/$stem-native-native-1.log" \
    ".ci/results/$stem-native-native--1.log" --csv .ci/macos-tiny-host.csv
```

Record OS, chip, compiler, git revision, initialization, completion counts
and the strict test summary alongside the CSV. SHA-256 of the Asahi inputs:
model `921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f`,
JFK WAV `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`.

### M1 macOS host-attention profile

The [capture](results/whisper-macos-tiny-host.csv) at `5a20728` uses
host attention forced with `--host-attention`, the shared ARM64 NEON
GELU and softmax max reduction, and an unpinned M1. Medians/p90 over
ten warm windows:

| Stage (ms) | Median | p90 |
|---|---:|---:|
| `whisper_full` wall | 129.14 | 132.61 |
| whisper.cpp encode | 70.31 | 76.41 |
| FreeANE encoder body | 65.01 | 69.96 |
| Host attention | 35.13 | 37.88 |
| QK | 8.44 | 9.00 |
| Softmax | 10.95 | 11.69 |
| AV | 5.80 | 6.27 |
| 18 projection calls | 17.58 | 19.48 |
| GELU including bias | 6.89 | 7.64 |
| LayerNorm | 1.37 | 1.43 |
| Decode | 41.45 | 45.73 |
| Wall outside encode | 56.45 | 60.82 |

Strict accuracy passed with maximum NRMSE 0.1375% on JFK and 0.2023%
across the extra clips, better than the previous `vDSP` GELU path
(0.2824%/0.3092%). GELU and softmax medians were neutral versus the
previous capture. macOS has no `kdm_*` fields: projections use
`whisper_window_run`, not KernelDMA. Keep profiled timings separate
from uninstrumented comparisons.

### M1 macOS blocks profile

The [capture](results/whisper-macos-tiny-blocks.csv) uses
`FREEANE_WHISPER_PROFILE=ON` (`.ci/blocks-profile`, `.ci/blocks-index`),
`OMP_NUM_THREADS=4`/`OPENBLAS_NUM_THREADS=4`, and `--blocks --strict`
with the four extra clips; maximum NRMSE 0.4098% (121 extra vectors).
`apple_attention_ms`/`apple_ffn_ms` are timed around the `attn_graph`/
`mlp_graph` segment runs in `src/whisper_native.cpp` and parsed by
`scripts/whisper_profile.py --blocks`. Medians/p90 over ten warm windows:

| Stage (ms) | Median | p90 |
|---|---:|---:|
| `whisper_full` wall | 83.23 | 84.23 |
| whisper.cpp encode | 28.66 | 29.12 |
| FreeANE encoder body | 23.72 | 24.27 |
| Apple attention segments (4) | 9.59 | 9.89 |
| Apple FFN segments (blocks 2-3) | 2.81 | 3.03 |
| 6 host projections (convolutions, FFN blocks 0-1) | 6.63 | 6.86 |
| GELU including bias | 2.34 | 2.52 |
| LayerNorm | 1.17 | 1.19 |
| Body remainder | 0.85 | 0.97 |
| Encode outside body | 4.86 | 5.02 |
| Wall outside encode | 54.46 | 55.72 |

A host-attention control with the same profiled build measured
wall 125.60 / encode 69.34 / body 64.24 / host attention 35.76 ms
(maximum NRMSE 0.2882%), matching the earlier host capture. The
dominant remaining body cost in `blocks` is the Apple attention
segments (9.59 ms); the host FFN blocks 0-1 projections and GELU
(6.63 + 2.34 ms) are the next candidates. Asahi hybrid, by contrast,
measured 64.00/148.12 ms encode/wall in its own run, so macOS `blocks`
is faster end-to-end; the profiles are not directly comparable in
absolute terms across machines.

### macOS `blocks` vs Asahi (recorded captures)

Warm medians (warmups excluded). The Asahi hybrid stage CSV is not
committed: only the summary capture
[whisper-asahi-tiny-hybrid.csv](results/whisper-asahi-tiny-hybrid.csv)
and the detailed host/packed profiles are. Stage figures for the
Asahi hybrid quoted below come from `todo.md`'s uncommitted detailed
run and are not CSV medians.

| Tiny.en JFK | Wall | Encode | Body | Outside body | Wall − encode |
|---|---:|---:|---:|---:|---:|
| macOS `blocks` (this capture) | 83.23 | 28.66 | 23.72 | 4.85 | 54.46 |
| Asahi hybrid, automatic | 150.63 | 66.66 | — | — | 83.92 |
| Asahi host-attention forced | 202.36 | 111.81 | — | — | 87.55 |

macOS `blocks` is 2.33× faster on encode and 1.81× on wall than the
Asahi hybrid, but the machines, OS, CPU cores and BLAS differ, so
encode/body are the ANE-relevant comparison; wall includes CPU
decode. Body breakdown where a stage CSV exists:

| Stage (ms) | macOS `blocks` | macOS host | Asahi packed host |
|---|---:|---:|---:|
| Body | 23.72 | 65.01 | 102.85 |
| Device attention | 9.59 (Apple segments) | — | — |
| Host attention | — | 35.13 | 62.84 |
| Projections | 6.63 (6 calls) | 17.59 (18 calls) | 28.25 (18 calls; 22.26 ioctl) |
| GELU / bias-residual / LayerNorm | 2.34 / 0.28 / 1.17 | 6.89 / 1.73 / 1.37 | 5.70 / 1.46 / 2.21 |
| Body remainder | 0.85 | 1.39 | 2.37 |
| Encode outside body | 4.85 | 5.19 | 14.70 |
| Decode | 39.73 | 41.45 | 64.39 |

Per-block attention: macOS Apple segments 2.40 ms/block (9.59/4),
macOS host 8.78 ms/block, Asahi packed host 15.71 ms/block
(QK 6.09 + softmax 2.35 + AV 6.12 per block; `*_avg` are worker-mean
sums over 4 blocks and do not add to the enclosing attention time).
Asahi register attention was recorded at 4.4 ms/block in `todo.md`
(uncommitted detailed run), between the macOS segment and host
paths. macOS `blocks` keeps only six host projections (convolutions
and FFN blocks 0-1) because segments absorb QKV/output and late
FFNs; Asahi hybrid's recorded host projections (conv + FFN blocks
0-1, 11.07 ms) play the analogous role. Decode dominates
Asahi's wall outside encode (64.39 ms vs macOS 39.73 ms) — a CPU
decoder difference, not ANE work.

## T8103 register segments (Asahi)

For an experimental timing comparison, repeat the Tiny hybrid
`ci_fused.py --registers --register-component hybrid --strict` invocation
with `--chain-head`. This selects `FREEANE_H13G_CHAIN_HEAD=1` and checks
that each register attention layer loaded a 69-task head. Three query
tiles share K/V and scratch space, with separate 64 KiB query and result
ranges per tile. This schedules six head submissions per Tiny register
attention layer instead of 18. Scratch reuse across tiles, accuracy and
speed require Asahi validation. Leave this option off for the baseline.

Start in the FreeANE repository on `perf/whisper-native` with the T8103
ANE driver, Git, CMake, a C++17 compiler, and OpenBLAS development files.
QKV and FFN use `src/h13g_programs.inc`; `src/h13g_segments.cpp` generates
the attention head at load time (verified by the `h13g-segments-cpp` CTest), so
the build needs no Python or NumPy; Python is only used by the test harness.

For a fresh whisper.cpp checkout, run the first three commands once.
Skip them if you already patched the pinned checkout above. Set the two
paths to your local F16 GGML checkpoints:

```sh
git clone https://github.com/ggml-org/whisper.cpp .ci/whisper
git -C .ci/whisper checkout c331e9ca30b539cb5104150cabd654b6d6cd011c
git -C .ci/whisper apply "$PWD/scripts/whisper-linux.patch"

TINY_MODEL=/path/to/ggml-tiny.en.bin
BASE_MODEL=/path/to/ggml-base.en.bin
bash scripts/check_asahi_registers.sh .ci/whisper "$TINY_MODEL" "$BASE_MODEL"
```

This builds without replay, tests the host path, FFN, attention and combined
path separately with zero mel input, then runs strict native and register
benchmarks. It stops at the first failure and leaves per-stage logs under
`.ci/register-check.*`. To build only the runtime, use a fresh directory:

```sh
cmake -S . -B build-registers -DCMAKE_BUILD_TYPE=Release \
  -DFREEANE_WHISPER_NATIVE=ON -DFREEANE_H13G_SEGMENTS=ON \
  -DBUILD_SHARED_LIBS=ON
cmake --build build-registers -j4
python3 scripts/prepare_native.py "$MODEL" .ci/native-bundle
export ANEFORGE_ENCODER="$PWD/.ci/native-bundle"
export ANEFORGE_DYLIB="$PWD/build-registers/libfreeane-whisper-native.so"
```

Use `FREEANE_NATIVE_GRAPH=register-hybrid` for the tested Tiny path.
For the strict CPU comparison use `--registers --register-component hybrid
--strict` in place of `--native --strict` in `scripts/ci_fused.py`.
This checks completion counts as well as decoder histories and logits.

For detailed Asahi diagnostics, build with `FREEANE_PROFILE=1` and set
`FREEANE_H13G_DUMP_DIR=/path/to/dumps` before running. `FREEANE_PROFILE`
enables both `FREEANE_WHISPER_PROFILE` and `FREEANE_KDM_PROFILE`, so host
and register stages are logged together. The profile build logs
`WhisperRegister layer=...` lines for QKV, head tiles, output
projection and FFN, plus register totals in the final `Whisper` line.
Convert the two per-turn `ci_fused` logs with
`python3 scripts/whisper_profile.py log-1.log log--1.log --register --csv register.csv`
to reproduce the per-window register breakdown.
The dump writes, once per program at startup, the exact BAR 0 payload
(commands padded to 16 bytes followed by coefficients), the 504-byte
bootstrap, and a text manifest with `td_count`, `tsk_size`, coefficient
offset and coefficient bytes. Decode a dump with
`python3 scripts/h13g_decode.py <dump>.bar0.bin` using only the first
`tsk_size` bytes. This is diagnostic only; normal inference needs neither
the profile build nor the dump directory. `scripts/check_asahi_registers.sh`
enables the dump when `FREEANE_PROFILE=1` or `FREEANE_DUMP=1`.
`register-attention` and `register-ffn` isolate individual components
(`--register-component attention` or `ffn`). The experimental `registers`
mode moves all four attention blocks and the two late FFNs to the ANE.
In the 2026-12-29 run it measured 51.77 ms encode / 137.56 ms wall with
fitted knots (see `todo.md`), but one repeat vector failed at 0.9760%
NRMSE. It is excluded from automatic selection.
No HWX, Apple compiler, replay plan, external
`ane` source tree or macOS build products are needed.

Only the Tiny.en hybrid has passed these hardware checks. Base and custom
tables remain experimental. See [register layout and validation](h13g-linear.md#whisper-register-segments).

## Generated macOS graph

With the native library and index above, prefix the CLI command with
`FREEANE_NATIVE_GRAPH=1` to generate the full MIL encoder from GGML in
memory. Apple compiles it for one submission per audio window. The first
compile took about 5 seconds for tiny.en and 10 seconds for base.en on M1.
This option is experimental and macOS-only.

To compare both full graphs, add `--graph-index .ci/native-bundle` and
`--graph-dispatch .ci/fused-install/lib/libfreeane-whisper-native.dylib`
to the full encoder benchmark below. `--strict` fails for both full graphs
on the tested English models. The generated graph matched the external
graph's logits exactly on JFK.

### macOS segments

`FREEANE_NATIVE_GRAPH=attention` keeps LayerNorm, activation and residual
math on the CPU. A single program per transformer block runs Q/K/V
projections, tiled attention, and the output projection. The output bias
is added after the residual on the host. `FREEANE_NATIVE_GRAPH=blocks`
also fuses both FFN projections and the activation starting at block 2
(zero-based), leaving the down-projection bias on the host. Its activation
uses the exponential and reciprocal form of tanh GELU. Both modes scale
the V projection by 64 as described below. Explicitly requesting either
mode requires successful segment compilation so benchmarks detect failures.

With full window programs, attention alone takes `2 + 3L` submissions
and blocks takes `4 + 2L` for `L` layers. Segments use the native library
and index. `--native` tests automatic selection; `--blocks` forces the
segmented implementation and verifies completed attention and FFN counts.

```sh
python3 scripts/ci_fused.py --blocks --strict \
  --binary .ci/fused-w/bin/fused-bench --audio .ci/whisper/samples/jfk.wav \
  --blas .ci/fused-plugins/bin/libggml-blas.so --model "$MODEL" \
  --dispatch .ci/fused-install/lib/libfreeane-whisper-native.dylib \
  --encoder .ci/native-bundle
```

### HWX reference export for segment MIL

The in-memory `_ANEInMemoryModel` path already invokes Apple's
compiler (`compileWithQoS`) but exposes no HWX bytes. For a reference
HWX of the exact segment MIL, set `FREEANE_MIL_DUMP_DIR` when running
`fused-bench` directly ( `scripts/ci_fused.py` strips `FREEANE_*` env
vars): `program::compile` then forces staging and copies
`model.mil`/`weights.bin` per `hexStringIdentifier`. The single-input
`tensor<fp16,[1,1,1500,d]> x` programs are the attention/FFN segments.
Export each with the MIL-direct `ANECCompile` tool (the form used by
the Whisper captures in `~/ane`; freedomtan's `coreml_to_ane_hwx`
instead goes mlmodel → espresso `net.plist` → `ANECCompile(h13)`):

```sh
clang++ -std=c++17 -fobjc-arc -O2 scripts/anecompiler_hwx_dump.mm \
    -framework Foundation -framework CoreFoundation -lobjc \
    -o .ci/anecompiler_hwx_dump
FREEANE_MIL_DUMP_DIR=$PWD/.ci/segment-mil-dump \
FREEANE_NATIVE_GRAPH=blocks ANEFORGE_ENCODER=$PWD/.ci/blocks-index \
ANEFORGE_DYLIB=$PWD/.ci/blocks-profile/libfreeane-whisper-native.dylib \
GGML_BACKEND_PATH=$PWD/.ci/fused-plugins/bin/libggml-blas.so \
.ci/fused-w/bin/fused-bench "$MODEL" 0 1 .ci/trace-dump < .ci/jfk.pcm
.ci/anecompiler_hwx_dump .ci/segment-mil-dump/<hex> .ci/segment-hwx/attention-1 [h13g]
python3 scripts/h13_common_decode.py .ci/segment-hwx/attention-1/model.hwx
```

Verified on M1 tiny.en: all 14 staged programs export to distinct
HWX files decodable by `scripts/h13_common_decode.py` — 6 segments
(4 attention at 1,523,712 bytes, 2 FFN at 2,441,216 bytes, weights
baked in) plus 8 matmul window programs (49,152–81,920 bytes; weights
are runtime inputs, not baked). The 12 submissions per window are
6 segment runs plus 6 window runs; the 14 staged programs are more
than 12 because matmul programs are shared at two row caps. The
manifest is
[whisper-all-mil-hwx-manifest.tsv](results/whisper-all-mil-hwx-manifest.tsv);
the decoded text for every task (candidate Common/L2 fields via
`scripts/decode_hwx_all.py`) is committed under
`results/whisper-all-mil-hwx-decoded/`. The HWX binaries themselves
stay in gitignored `.ci/`. The dump is
diagnostic only; normal inference needs neither the env var nor the
tool. Exporting to `h13g` gives an Asahi-relevant reference; the
in-memory execution path is unchanged and hardware-unvalidated for
any replay of these HWX files.

### Experimental full graph and validation

`FREEANE_NATIVE_GRAPH=selective` builds a second experimental full graph on
macOS. It evaluates the tanh GELU formula in both convolutions and the
first three FFNs. Each block scales V (including the bias) by 64 and
divides the attention output matrix by 64 when packing the MIL constants.
The checkpoint is untouched. Small half weights can lose precision in
this transformation. **This graph also fails strict qualification.**

For a standalone candidate gate use `--selective`, `--attention` or `--blocks` in place of `--native`
with the same native library and index. Rebuild `fused-bench` after
updating: its first warmup records the token IDs preceding each logit row.
The Python gate checks histories, raw argmaxes, transcripts and per-row
relative error on JFK, its first five seconds and a repeat separated by
one second of silence. Repeat `--clip path.wav` for additional untimed
comparisons (mono 16 kHz PCM16, at most 30 seconds). Use `--strict` to
fail if **any** relative error reaches 0.5%. On macOS `--parity` adds
the unmodified generated graph as a speed control, requires the same
numerical gate for the candidate, and requires both encode and wall
medians to be within 5% of the control or faster (two rounds of eight
measured runs each). It does not compare against external ANEForge.
The benchmark prints total
wall time inside `whisper_full`, excluding initialization and warmups.
See [the parity review](whisper-parity-plan.md) for experiment details.

## Full encoder and benchmarks

`bash scripts/build_fused.sh .ci/whisper dispatch` builds both libraries
and an unmodified macOS CLI and benchmark driver. On Linux this additionally
requires the external `ane/whisper` replay source (`FREEANE_ASAHI_SOURCE`,
default `$HOME/ane/whisper`, revision `6d69a20`). Check its distribution
terms separately. For the macOS full graph use the matching channels-first
MIL bundle described in [the reference integration](whisper-fused.md).
For Linux prepare the corresponding pinned multilingual checkpoint as follows:

```sh
PYTHONPATH="$HOME/ane" python3 -m whisper.pr_encoder_replay prepare \
    --checkpoint "$MODEL" --kernels "$HOME/ane/whisper/kernels/pr3905/base" \
    --output .ci/replay-base
python3 scripts/prepare_replay.py .ci/replay-base
```

Match the kernel size to the checkpoint. Verify the native fixtures as
described in `ane/whisper/docs/pr3905-packing.md` before hardware use.
`prepare_replay.py` checks payload hashes, writes the port descriptor and
links the original position payload. The loader passes a `model.mil` path
as an ABI convention; the Linux runtime reads the replay directory.

```sh
export ANEFORGE_DYLIB="$PWD/.ci/fused-install/lib/libfreeane-whisper.$ext"
export ANEFORGE_ENCODER="$BUNDLE"
.ci/fused-w/bin/whisper-cli -ng -t 4 -l en -m "$MODEL" -f .ci/whisper/samples/jfk.wav
python3 scripts/ci_fused.py --binary .ci/fused-w/bin/fused-bench \
    --audio .ci/whisper/samples/jfk.wav --model "$MODEL" --encoder "$BUNDLE" \
    --dispatch "$ANEFORGE_DYLIB" --strict
```

On Mac add `--blas .ci/fused-plugins/bin/libggml-blas.so` for an Accelerate
control, and `--aneforge /path/to/libane_e5rt_dispatch.dylib` to compare
the same graph. For native validation use `--native`, the native library
and index directory instead. The manual hardware workflow runs both gates
and preserves failure status. On macOS provision `~/.local/share/freeane/base.en`
and on Linux `~/.local/share/freeane/base` as described above.

### M1 macOS validation

Four threads, greedy JFK 11 seconds, two rounds in reverse order with two
warmups and five measurements each. Median `whisper_full` time excluding
initialization. CPU + BLAS controls were measured separately for each pair.

| Model | Full FreeANE | Generated graph | Host attention (historical) | Native CPU control |
|---|---:|---:|---:|---:|
| tiny.en | 72.93 ms | 75.06 ms | 145.40 ms | 173.04 ms |
| base.en | 124.44 ms | 123.43 ms | 254.97 ms | 335.01 ms |

External and generated full graphs failed the
0.5% numerical gate relative to CPU (3.0579% and 1.9127%). Native passed
on JFK, the 5-second prefix and a repeated clip (max 0.3018% on 80 vectors
and 0.2475% on 82 vectors). These variants do not establish broader WER.
See the separate Asahi measurements above for Linux host attention.
