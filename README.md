# FreeANE

FreeANE runs FP16 matrix multiplication on the Apple Neural Engine from C or
C++. It uses the `ane` kernel driver directly on Asahi Linux and Apple's
private `AppleNeuralEngine.framework` on macOS. The library needs no
Python, `ane.so` or third-party ANE SDK.

The C API may change.

## M1 prefill

The [optional llama.cpp patch and measurements](docs/results/pp512/asahi/README.md)
raise SmolLM2 `pp512` on Asahi from 2,059 to 2,466 tok/s, matching the
2,466 tok/s macOS trace on the same base revision. The patch optimizes CPU
attention and avoids a large FFN copy. It is separate from the library build.

## Deferred known issues

- [Large FP16 weight tiles slow down above 64 MiB](docs/m1-weight-timing.md).
  The Linux runtime splits tiles at the cap, so larger models still run; only
  attribution is left, and it needs calibrated counters or a second M1.
  Revisit when a model's tiles exceed the cap and the extra submissions
  measurably hurt.

## Platform limits

- Linux hardware support is limited to the base M1 (T8103). See the
  [proposal for other ANE generations](docs/omarchy-ane.md).
- Single-token decode uses a full 32-row tile on both platforms. The
  scheduling hint `freeane_prefers_matmul` recommends CPU for one row.
  Adapters using this hint can force ANE with `FREEANE_FORCE_MATMUL=1`.
  The direct C API always runs on the selected backend.
- The macOS backend is experimental. Private APIs can change and are
  unsuitable for the Mac App Store.

## Quick start

On Asahi Linux, load the installed driver and check device access. On M1,
iBoot preloads the firmware. Use one ANE process at a time.

```sh
sudo modprobe ane
ls -l /dev/accel/accel*
```

Build from the FreeANE root with CMake and a native ARM64 compiler.
On macOS, use Apple Command Line Tools.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j4
ctest --test-dir build --output-on-failure
cmake --install build
```

The Linux runtime finds the base M1 ANE by device-tree compatibility and
checks the opened DRM node. Its number can vary. Use
`ctest --test-dir build -E '^hardware'` for device-independent checks.
The default build is static. Use `-DBUILD_SHARED_LIBS=ON` for a shared library.

### Matrix multiplication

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

For one call use `freeane_matmul(dev, m, n, k, x, w, y)` as in
[examples/matmul.c](examples/matmul.c). For repeated calls, prepare `W`
once and reuse the plan for subsequent inputs. For binary16 activations
use `freeane_matmul_fp16` or `freeane_run_fp16` with the same weight plan.
Both variants return FP32 output and apply the same scaling. `freeane_run`
returns 1 on success. Discard the output on failure. Free plans before
closing the device. FreeANE scales rows by powers of two before FP16
conversion and reverses that scaling on output. On Linux it also rescales
tiny weight channels. FP16 readout and fixed-point products still introduce
[rounding and underflow](docs/m1-boundaries.md#precision-sweep).

After a Linux submission error, release all plans, close the device and
open it again. Invalid inputs and allocation failures leave it usable.

For CMake, use `find_package(freeane 0.1 CONFIG REQUIRED)` and link
`freeane::freeane`. See [tests/matmul.cpp](tests/matmul.cpp) for plan reuse.
Static linking from C requires a C++ compiler, enabled by the package.

## License and references

Original FreeANE code is MIT-licensed; see [LICENSE](LICENSE) and the
[licensing note](license_note.md).

The [M1 register encoder](docs/h13g-linear.md) generates four linked tasks
from the padded tile dimensions. The Linux ABI
definitions follow Eileen Yoon's Asahi `ane_accel` UAPI, dual-licensed
GPL-2.0-only OR MIT; see [LICENSE.ane-uapi](LICENSE.ane-uapi).

- [Build and hardware CI](docs/ci.md)
- [M1 pp512 investigation: CPU and ANE traces, MIL and Asahi registers](docs/results/pp512/README.md)
- [H13 command validation and simulation](docs/simulation.md)
- [H13G compared with Apple's compiler](docs/h13g-vs-apple.md)
- [M1 accumulator limits and KernelDMA measurements](docs/m1-boundaries.md)
- [Why KernelDMA splitting stays disabled on base M1, with M1 Max comparison](docs/m1-boundaries.md#independent-base-m1-and-m1-max-results)
- [FreeRKNPU comparison](docs/freerknpu-review.md)
- [Linux driver and generation proposal](docs/omarchy-ane.md)
