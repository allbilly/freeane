# FreeANE compared with FreeRKNPU

Compared with [FreeRKNPU `be91d45`](https://github.com/allbilly/freerknpu/tree/be91d45487c7941a61db634d2558efe6870cdfcf),
the upstream HEAD checked during this review. Both libraries build device
commands directly and expose synchronous `X Wᵀ` through C. The boards,
clocks and drivers differ; throughput numbers are specific to each platform.

## Runtime and API

| Capability | FreeRKNPU | FreeANE on Linux |
| --- | --- | --- |
| Target | RK3588/S, vendor `rknpu` or mainline `rocket` | Base M1 T8103, Asahi `ane` |
| Input / weights / output | FP16 / FP16 / FP32 | FP16 or FP32 / FP16 / FP32 |
| Dimensions | M ≤ 512, K ≤ 4096, positive N | Positive M/N/K, bounded by address space and available memory |
| Execution | One call or reusable weights | `freeane_matmul[_fp16]` or `freeane_prepare` and `freeane_run[_fp16]` |
| Discovery | Driver selection and fallback | Scan accelerator nodes, verify device-tree ID, device number, DRM name and major version |
| Error reporting | Negative errno | Existing null/zero convention; discard output on failure |
| Ownership | Device close frees live weights | Caller releases plans before device close |
| Distribution | Static/shared CMake packages | Static by default, optional shared, versioned CMake package |

FreeANE splits M, N and K into native submissions. K partials are rescaled
and added on the host, normally in FP32 with wider sums for extreme FP32
inputs. See the [encoder and tiling notes](h13g-linear.md).
The FP16 activation path reads binary16 bit patterns directly, applies the
same finite-value checks and power-of-two scaling as FP32 inputs, and uses
the same prepared plans. The test-only raw probe bypasses scaling.

Linux releases partially prepared buffers on failure. Invalid inputs and
allocation failures leave the device available. A failed submit retires
that handle: release the plans, close, reopen and prepare again. Calls on
one device serialize; callers must finish using a handle before freeing it.
The API retains these ownership and return conventions for existing clients.

## Verification

- `scripts/ci_build.sh` checks C and C++ callers against the installed
  package, including a C-only CMake project. Use `shared` for shared
  libraries and `sanitize` for Linux address and undefined-behavior checks.
- `tests/discovery.cpp` uses temporary sysfs fixtures and mocked DRM version
  responses. `tests/runtime.cpp` uses file-backed mappings and injected
  allocation, mapping and submit failures. Neither opens an ANE device.
- `tests/matmul.cpp` checks dense and sparse matrices, odd tails, scaling,
  invalid activations, plan reuse and switching weights. The ORACLE and RTL
  builds exercise the same public API. The physical M1 also runs the
  [C example](../examples/matmul.c).
- The [integration pipeline](ci.md) runs linked and dynamically loaded GGML
  `MUL_MAT` tests and compares SmolLM2 greedy text with a CPU-only run.
  The GGML adapter resides in the separate llama.cpp repository.

## Matmul PR checklist

- Keep one public matmul contract for Asahi and macOS. Test the one-shot and
  prepared paths, including failure and reuse. Keep new operators on `fea/*`.
- Like FreeRKNPU's two-driver checks, run the same adapter commit on both
  hosts. Select `both` in [hardware CI](ci.md) and retain separate results.
  Record unavailable hardware as untested, even when simulation passes.
- Compare CPU and ANE using the same build, model and thread count. Report
  prompt processing and generation separately with trial ranges and host load.
  A lower submission count alone does not establish a throughput gain.

## Platform differences

The Rockchip-specific driver selector, vendor exclusive mode and clock
controls have no verified counterpart on this M1 driver. FreeANE requires
one ANE client at a time. DRM version checks identify the driver family;
they cannot negotiate private command features. The macOS backend uses a
separate experimental framework implementation and has narrower limits.
Hosted CI and macOS hardware results require their respective runners.

See [M1 performance measurements](performance.md#m1-characterization-and-engineering-decisions)
for prepared versus one-shot benchmarks, clock and thermal tracking, and
regression threshold guidance.

## Reference checks

- [Public API and failure contract](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/include/freerknpu.h)
- [Package installation and tests](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/CMakeLists.txt)
- [Hardware workflow](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/.github/workflows/hardware.yml)
- [Benchmark and regression checks](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/scripts/ci_perf.sh)
