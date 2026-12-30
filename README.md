# FreeANE

FreeANE is a C and C++ library for FP16 matrix multiplication on the Apple
Neural Engine (ANE). It computes `Y = X Wᵀ` and lets you prepare weights once
for repeated calls. The library requires no Python or third-party ANE SDK.

| Platform | Requirements |
| --- | --- |
| Asahi Linux | Base Apple M1 (T8103), `ane` kernel driver and read/write access to the ANE device |
| macOS | Apple silicon and Command Line Tools. The experimental backend uses Apple's private `AppleNeuralEngine.framework` and is unsuitable for the Mac App Store. |

The optional [Whisper dispatch libraries](docs/whisper-dispatch.md) work with
the existing whisper.cpp encoder interface. On Asahi, the
[Tiny.en register path](docs/whisper-dispatch.md#m1-asahi-tinyen-validation)
passed all 80 decoder checks on JFK, its prefix and a repeated clip.
Select `registers` explicitly; Tiny.en defaults to hybrid in segment builds.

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

For a single multiplication, see [examples/matmul.c](examples/matmul.c).
For repeated calls, keep the plan returned by `freeane_prepare` and reuse it
with new inputs. Calls are synchronous.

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

An opt-in [prompt lookup experiment](docs/m1-speculation.md) measured
1.09× greedy throughput on each of two short prompts at verification
width 4. The repetitive control reached 3.90×. This test uses SmolLM2
and a separate harness from the 128-token generation benchmark above.

For host-side profiling of FreeANE runs, see
[Coreglass](docs/coreglass.md): a read-only observer and ANE busy-time
specification, not a driver or baseline gate.

### M1 matrix throughput

![M1 roofline for five SmolLM2 projections on Asahi Linux and macOS](docs/roofline-compare.png)

On Asahi Linux, the four-thread CPU was faster on all five single-row
projections. At 512 rows, FreeANE was **11.6–31.7× faster** and peaked at
**925.35 GFLOP/s** on the vocabulary projection. That point computes logits
for all 512 rows, which generation rarely needs.

Each point is the median of three trials with prepared weights. Dashed lines
show the observed bounds for each sweep. The macOS panel uses an earlier run.
[Measurements and methodology](docs/performance.md#prepared-matrix-multiplication)

## Limits and further reading

Linux tiles larger matrices automatically. Each submission handles up to
32 rows, 16,384 output columns and 4,096 reduction terms, subject to a
[64 MiB weight limit per tile](docs/m1-weight-timing.md). On macOS,
`N × K` must fit within 134,217,728 elements (256 MiB of FP16 weights).

- [Build and hardware CI](docs/ci.md)
- [Prefill traces and optional llama.cpp patch](docs/results/pp512/asahi/README.md)
- [M1 register encoder](docs/h13g-linear.md), [command validation](docs/simulation.md) and [Apple compiler comparison](docs/h13g-vs-apple.md)
- [Accumulator and DMA limits](docs/m1-boundaries.md) and [support for other ANE generations](docs/omarchy-ane.md)

## License

Original FreeANE code is [MIT-licensed](LICENSE). See the [licensing note](license_note.md).
The Linux ABI definitions follow Eileen Yoon's Asahi `ane_accel` UAPI and are
[dual-licensed GPL-2.0-only or MIT](LICENSE.ane-uapi).
