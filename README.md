# FreeANE

FreeANE is a C and C++ library for FP16 matrix multiplication on the Apple
Neural Engine (ANE). It computes `Y = X Wᵀ` and lets you prepare weights once
for repeated calls. The library requires no Python or third-party ANE SDK.

| Platform | Requirements |
| --- | --- |
| Asahi Linux | Base Apple M1 (T8103), `ane` kernel driver and read/write access to the ANE device |
| macOS | Apple silicon and Command Line Tools. The experimental backend uses Apple's private `AppleNeuralEngine.framework` and is unsuitable for the Mac App Store. |

## Build and run

On Asahi Linux, load the installed driver and check device permissions.
FreeANE locates the ANE automatically. Run one ANE process at a time.

```sh
sudo modprobe ane
ls -l /dev/accel/accel*
```

On either platform, run these commands from the repository root with CMake
and a native ARM64 compiler:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j4
./build/example-matmul  # prints 0.5
ctest --test-dir build --output-on-failure
cmake --install build
```

Without device access, skip the example and run `ctest --test-dir build -E '^hardware'`.
The default build is static. Add `-DBUILD_SHARED_LIBS=ON` to build a shared library.

## Use the C API

SmolLM2 projection shapes on the base M1, Asahi Linux. Each row reports the
median of three trials of eight GGML calls each. Weight preparation is outside
the timed calls. GFLOP/s counts useful work before padding.

| Shape         |   M |    N |    K |  us/call | GFLOP/s |
| ------------- | --: | ---: | ---: | -------: | ------: |
| Attention Q/O | 512 |   576 |  576 |  1032.55 |  329.03 |
| Attention K/V | 512 |   192 |  576 |   641.30 |  176.59 |
| FFN up/gate   | 512 |  1536 |  576 |  2542.81 |  356.29 |
| FFN down      | 512 |   576 | 1536 |  1575.42 |  575.06 |
| Vocabulary    | 512 | 49152 |  576 | 80780.66 |  358.89 |
| Attention Q/O |   1 |   576 |  576 |    66.04 |   10.05 |
| Attention K/V |   1 |   192 |  576 |    38.68 |    5.72 |
| FFN up/gate   |   1 |  1536 |  576 |   137.31 |   12.89 |
| FFN down      |   1 |   576 | 1536 |   130.11 |   13.60 |
| Vocabulary    |   1 | 49152 |  576 |  4390.95 |   12.90 |

### llama.cpp inference

With the [F16 adapter for llama.cpp](https://github.com/allbilly/llama.cpp/tree/freeane-pr1)
at `~/llama.cpp`, run the paired benchmark from the FreeANE root:

```sh
# Build both backends, fetch and verify SmolLM2-135M-Instruct F16, then test.
bash scripts/ci_llamacpp.sh ~/llama.cpp

# Repeat the forced-offload benchmark on Asahi Linux.
export FREEANE_FORCE_MATMUL=1
taskset -c 4-7 .ci/dl/bin/llama-bench \
  -m "$HOME/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf" \
  -p 512 -n 128 -r 3 -t 4 -dev FreeANE -ngl 99 -fa 1
```

| Test (tokens/s)     | Host        | FreeANE                      | CPU-only                   | FreeANE / CPU | FreeANE GFLOP/s |
| ------------------- | ----------- | ---------------------------- | -------------------------- | ------------: | --------------: |
| `llama-bench` pp512 | Asahi Linux | 1255.370 (1239.910–1259.380) | 180.274 (175.851–206.174)  |     **6.96×** |           337.7 |
| `llama-bench` tg128 | Asahi Linux | 65.381 (64.314–66.574)       | 92.233 (90.223–93.916)     |     **0.71×** |            17.6 |
| `llama-bench` pp512 | macOS 27.3  | 2538.630 (2528.030–2577.620) | 527.990 (524.526–574.128)   |     **4.81×** |           682.9 |
| `llama-bench` tg128 | macOS 27.3  | 30.726 (28.392–31.432)       | 181.859 (150.421–188.919)   |     **0.17×** |             8.3 |

These historical results and the coverage table below predate the F16-only
adapter. That adapter leaves single-row decode on CPU by default. Set
`FREEANE_FORCE_MATMUL=1` to include it in ANE tests. Q8_0 expansion and graph
fusion are isolated on `freeane-fea/quantized-fusion`.

Median (range) of three trials after warm-up, Flash Attention on. Effective
GFLOP/s is `tokens/s × 2 × 134.5M parameters`. The Asahi Linux rows used CPUs
4-7; macOS 27.3 ran on an Apple M1 MacBook Air with four threads and host load
1.49–2.57. Eight-token greedy completions matched CPU on both systems (1,704
ANE submissions on Asahi, 1,208 on macOS). Clocks were unpinned on shared
hosts. [Asahi trials and host conditions](docs/performance.md).

Later NEON tile and hybrid decode changes reached 2,573.83 tok/s `pp512`
(FreeANE 4T) and 140.07 tok/s hybrid `tg128` (median of four rounds); see the
[updated measurements](docs/performance.md#updated-neon-and-hybrid-decode-results).

| Hardware          | OS / kernel            | Interface                 | Status                                          |
| ----------------- | ---------------------- | ------------------------- | ----------------------------------------------- |
| Apple M1 (T8103)  | Asahi Linux `7.1.13+`  | `ane` driver              | 161/161 `MUL_MAT` cases passed, linked and dynamic |
| Apple M1 (T8103)  | macOS 27.3             | `AppleNeuralEngine`       | 161/161 `MUL_MAT` cases passed, linked and dynamic; experimental |

### Roofline

The [M1 decode replay and plot](docs/decode.md) compare the single-row cost
of each projection and the scheduling change for batches of 9–32 rows.

![Apple M1 roofline: FreeANE vs CPU on SmolLM2 projection shapes](docs/roofline-compare.png)

*Prepared weights, 55 shapes per host. CPU led all five single-row projections
on both. At 512 rows FreeANE led all five on both hosts (Asahi 3.0×–11.3×,
macOS 3.0×–9.2×). Peak FreeANE throughput: 575.1 GFLOP/s on Asahi, 1190.3 on
macOS. Dashed lines show empirical bounds for each sweep.*
[Asahi data](docs/results/roofline.csv) ·
[macOS data](docs/results/roofline-macos.csv) · [Reproduce the plot](docs/performance.md#regenerate-the-sweep-and-chart)

## Use

The [C API](include/freeane.h) computes `Y = X W^T` synchronously.

| Array | Dimensions | Element type        |
| ----- | ---------- | ------------------- |
| X     | M × K      | `float` or `uint16_t` binary16 |
| W     | N × K      | `uint16_t` binary16 |
| Y     | M × N      | `float`             |

Use contiguous row-major arrays. Each `uint16_t` holds the bits of an FP16
value. Input and output must be disjoint.

- M is positive. The llama.cpp adapter accepts M up to 512.
- Linux accepts positive N and K. Each ANE submission handles up to 32 rows,
  16,384 output columns and 4,096 reduction terms (capped so each tile's
  weight buffer stays ≤ 64 MiB, e.g., 8,192 columns at K=4,096). FreeANE
  pads edge tiles and adds rescaled K partials on the host. All prepared tiles
  must fit in memory. `freeane_supported` checks geometry, not allocation success.
- On macOS, N and K must be positive with N × K at most 134,217,728
  (256 MiB of FP16 weights). Check
  `freeane_supported(n, k)` before preparing a matrix.

```c
#include <freeane.h>
#include <stdio.h>

int main(void) {
    static const uint16_t w[576 * 576] = {0x3800}; // 0.5, then zeros
    float x[576] = {1.0f}, y[576];
    freeane_device *dev = freeane_open();
    if (!dev) return 1;

    freeane_weight *plan = freeane_prepare(dev, 576, 576, w);
    int ok = plan && freeane_run(plan, 1, x, y);
    if (ok) printf("%g\n", y[0]); // 0.5
    freeane_weight_free(plan);
    freeane_close(dev);
    return ok ? 0 : 1;
}
```

Use contiguous row-major arrays. Each `uint16_t` stores the bits of an IEEE
binary16 value. Input and output buffers must be disjoint.

| Array | Shape | Element type |
| --- | --- | --- |
| Input `X` | M × K | `float` for `freeane_run`, `uint16_t` for `freeane_run_fp16` |
| Weights `W` | N × K | `uint16_t` |
| Output `Y` | M × N | `float` |

- Use positive dimensions. `freeane_supported(n, k)` checks geometry. Preparing
  the weights can still fail if memory is insufficient or macOS compilation fails.
- `freeane_run` returns 1 on success. Discard output on failure. After a Linux
  submission error, free all plans, close the device and reopen it.
- FP16 conversion and fixed-point products can cause [rounding and underflow](docs/m1-boundaries.md#precision-sweep).

The [C API](include/freeane.h) may change. To use the installed library from
CMake, add the install prefix to `CMAKE_PREFIX_PATH` and link the imported target:

```cmake
find_package(freeane 0.1 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE freeane::freeane)
```

## llama.cpp

Follow the [adapter checkout and test instructions](docs/ci.md) for this branch.
With the matching llama.cpp checkout at `~/llama.cpp`, run:

```sh
bash scripts/ci_llamacpp.sh ~/llama.cpp
```

Prompt processing batches many rows. Single-token generation uses only one
row of a 32-row tile, so `freeane_prefers_matmul` recommends CPU for that
case. Adapters that use this hint can force ANE execution with
`FREEANE_FORCE_MATMUL=1`. Direct C API calls always use the selected backend.

### M1 performance

SmolLM2-135M-Instruct F16 on a base M1 running Asahi Linux 7.3.8+.
Each row compares the same mode before and after the NEON and scheduling
changes, in tokens per second.

| Workload | Configuration | Before | After | Change |
| --- | --- | ---: | ---: | ---: |
| 512-token prompt | FreeANE, 4 threads, passive OpenMP wait | 2,379.17 | 2,573.83 | +8.2% |
| 128-token generation | Forced ANE, QKV ordering | 85.98 | 90.87 | +5.7% |
| 128-token generation | Experimental CPU + ANE split, QKV ordering | 99.15 | 140.07 | +41.3% |

The generation figures are medians of four rounds. The four-thread CPU
reference measured 94.74–108.32 tokens/s. Hybrid decode requires the
[split-decode adapter](https://github.com/allbilly/llama.cpp/tree/freeane-fea/split-decode)
and explicit opt-in. See [benchmark settings and historical results](docs/performance.md)
and the [decode experiments](docs/decode.md).

## Limits and further reading

Linux tiles larger matrices automatically. Each submission handles up to
32 rows, 16,384 output columns and 4,096 reduction terms, subject to a
[64 MiB weight limit per tile](docs/m1-weight-timing.md). On macOS,
`N × K` must fit within 134,217,728 elements (256 MiB of FP16 weights).

- [Build and hardware CI](docs/ci.md)
- [Prepared matrix benchmarks](docs/performance.md#prepared-matrix-multiplication) and [M1 roofline chart](docs/roofline-compare.png)
- [Prefill traces and optional llama.cpp patch](docs/results/pp512/asahi/README.md)
- [M1 register encoder](docs/h13g-linear.md), [command validation](docs/simulation.md) and [Apple compiler comparison](docs/h13g-vs-apple.md)
- [Accumulator and DMA limits](docs/m1-boundaries.md) and [support for other ANE generations](docs/omarchy-ane.md)

## License

Original FreeANE code is [MIT-licensed](LICENSE). See the [licensing note](license_note.md).
The Linux ABI definitions follow Eileen Yoon's Asahi `ane_accel` UAPI and are
[dual-licensed GPL-2.0-only or MIT](LICENSE.ane-uapi).
