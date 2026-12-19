# FreeANE compared with FreeRKNPU

Review of FreeANE `c7acc1a` plus the [measurement tools](performance.md)
against [FreeRKNPU `be91d454`](https://github.com/allbilly/freerknpu/tree/be91d45487c7941a61db634d2558efe6870cdfcf).
This compares capabilities and release checks. The boards, memory systems,
worker policies and test protocols differ, so their throughput figures are
not a controlled hardware comparison.

## What already works

- A synchronous C API with reusable FP16 weights, batched matrix multiplication,
  a static CMake package and a separate llama.cpp backend. FreeANE accepts
  FP32 activations and returns FP32 output. FreeRKNPU accepts FP16 activations.
- Base M1 Linux hardware tests, linked and dynamically loaded GGML tests
  (16 cases each), checksum-pinned SmolLM2 F16 inference, CPU comparison and
  a prepared-weight roofline. Q8_0 weights are converted to FP16 by GGML.
- Workflow definitions for hosted ARM64 builds, Linux sanitizers, pinned
  llama.cpp revisions, protected physical runners and log artifacts. Local
  tests passed on M1 Linux. Workflow files alone do not demonstrate a hosted
  run, reviewer configuration or access to a physical Mac.

## Before publishing the first integration

| Priority | Gap                     | Smallest useful change                                                                                                        |
| -------- | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| 1        | Distribution rights     | Choose a license for original FreeANE code. Audit the embedded stream's provenance and notices. `LICENSE.qwen3.c` covers upstream material only. |
| 2        | Reproducible dependency | Publish matching revisions, add a CMake package version file and test a clean install. Pin a tested FreeANE version in llama.cpp. |
| 3        | Consumer compatibility  | Compile and run independent C and C++ consumers against the installed package. Check C++ runtime linkage from a C-only project.  |
| 4        | Error handling          | Specify status codes, invalid arguments, device loss, partial-output validity and reopen behavior. Test allocation and ioctl failures without hardware. |
| 5        | Discovery               | Replace the fixed `accel0` assumption with tested node discovery and ABI checks. Reject wrong drivers and unsupported SoCs.      |
| 6        | Release evidence        | Record hosted build and approved hardware job links for each supported platform. Keep macOS experimental until tested on a Mac. |

The Linux driver currently returns null or zero on failure. Discard the whole
output if `freeane_run` fails: earlier row batches may already have completed.
Destroy weights before closing the device. FreeRKNPU's negative errno codes,
device retirement rules and close semantics do not transfer to FreeANE.

## Follow-up work

- **Testing.** FreeRKNPU has dedicated C API, discovery, mocked runtime and
  installed consumer tests. FreeANE's hardware-free API test is limited.
  Add stale weights, non-finite input, partial initialization, cleanup and
  failure recovery cases. Test GGML cache invalidation on writable buffers.
  Compare greedy token IDs in CI; the current script compares completion text.
- **Performance.** FreeRKNPU's published llama.cpp comparison alternates CPU
  and accelerator runs with clock checks. Its separate regression gate compares
  prepared and unprepared accelerator matmul latencies to stored baselines.
  FreeANE reports three samples without enforcing a threshold. Alternate
  backend order, record runner-specific variance and establish a repeatable
  baseline before adding a gate. Track prepared and cold weights separately.
  The current roofline measures prepared GGML calls only.
- **Packaging and maintenance.** Add a minimal C example, contributor guide
  and formatter check. FreeRKNPU tests shared and static libraries. FreeANE
  currently builds a static archive; the dynamic GGML plugin is a separate
  artifact. A shared FreeANE library is optional.
- **Device scope.** FreeRKNPU supports two Linux driver families. FreeANE
  has one verified Linux target and an experimental macOS implementation.
  See the [generation proposal](omarchy-ane.md) before adding another device.

Keep the first llama.cpp PR focused on `MUL_MAT`. A one-shot API, fusion,
hybrid scheduling and additional ANE generations can be evaluated separately.

## Reference checks

- [Public API and failure contract](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/include/freerknpu.h)
- [Package installation and tests](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/CMakeLists.txt)
- [Hardware workflow](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/.github/workflows/hardware.yml)
- [Benchmark and regression checks](https://github.com/allbilly/freerknpu/blob/be91d45487c7941a61db634d2558efe6870cdfcf/scripts/ci_perf.sh)
