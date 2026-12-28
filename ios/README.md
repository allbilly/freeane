# FreeANE iPhone research app

## Dynamic weights on SE 2 and M1 (experimental private API)

For sustained throughput use the 128-row M1 build below with
`.ci/ir-host/FreeANEPhone "$GGUF" --throughput`. It runs CPU and hybrid
inference with 128 prompt tokens, 64 decode steps, one cold and three
warm passes per backend, comparing all 260 token positions. The M1
ANECIR harness defaults to six batch threads and four decode threads.
Override with `FREEANE_THREADS` (both) and `FREEANE_BATCH_THREADS`
(batch only) in throughput mode. iOS retains two threads. Earlier M1
measurements below used two threads; reproduce that setting with
`FREEANE_THREADS=2` in throughput mode for the longer decode test.

Set `FREEANE_PROFILE=1` before launching to print per-pass microseconds
per projection. Input includes row scaling and IOSurface access, evaluation
includes the synchronous Apple runtime call and device work, and output
includes IOSurface access, conversion and rescaling. The timer does not
separate host dispatch from hardware latency. Leave profiling unset for TPS.

On M1, alternating three launches per build against `fc7b2cb` gave these
medians over nine warm passes per build (128 prompt tokens, 64 decode
steps). Each launch matched 260 greedy token positions with CPU. Maximum
RSS is the median of three `/usr/bin/time -l` process peaks.

| ANECIR | Prompt tok/s | Decode tok/s | Combined compute ms | Max RSS MiB |
|---|---:|---:|---:|---:|
| Staged | 1503.85 | 169.62 | 462.45 | 701.4 |
| Direct IOSurface conversion | 1516.64 | 170.24 | 460.57 | 501.2 |

The single-tier path keeps weights in their bound surfaces and reuses
evaluation options. CPU decode is unchanged. This measurement does not
cover A13.

On the physical iPhone SE 2 (A13, iOS 18.0), the same `--throughput`
workload with `--coreml-smollm` and two threads per phase produced:

| Backend | Cold pp128 | Warm pp128 | Warm decode | Combined warm compute |
|---|---:|---:|---:|---:|
| CPU | 243.21 | 229.59 | 52.22 | 1743.89 ms |
| ANECIR prefill + CPU decode | 156.49 | 585.56 | 67.07 | 1166.88 ms |

Rates are tok/s. Warm columns are separate medians of three passes.
CPU ran first. Both paths decode on CPU, so the decode difference cannot
be attributed to ANE acceleration. All 260 token positions matched, and
the app PID logged 828 successful direct ANE completions (207 per pass).
The approved one-run build allowed four additional private loads, bringing
the persistent ledger to 28. The source default remains 24.

The ANECIR build uses the system compiler and four legacy Espresso graphs
with two runtime FP16 inputs each. It bypasses Core ML placement decisions.
It does not load standalone HWX. Credit: Koan-Sin Tan's
[ANECIR loading example](https://github.com/freedomtan/ane_pmu_profiler)
and [Espresso conversion workflow](https://github.com/freedomtan/coreml_to_ane_hwx).
Requires the matching llama.cpp checkout specified below.

Run the offline check below with `--h12` and export its printed `PROBE_DIR`.

```sh
ANECIR=ON IR_ROWS=128 bash ios/build.sh
# Mac host comparison on M1
cmake -G Ninja -S ios -B .ci/ir-host -DPROBE_DIR="$PROBE_DIR" \
  -DLLAMA="$HOME/llama-freeane-ios" -DCMAKE_BUILD_TYPE=Release \
  -DANECIR=ON -DIR_ROWS=128
cmake --build .ci/ir-host --target FreeANEPhone
.ci/ir-host/FreeANEPhone "$GGUF" --coreml-smollm --h12-timing
```

Use `IR_ROWS=32` for the narrow build. The Xcode project uses `h12` and
the Mac harness `h13`. Sign the probe app and use the GGUF transfer steps
below. Launch `--coreml-smollm` for prefill, `--h12-decode` to force all
210 projections even for single tokens. With normal CPU decode, final
layer pruning leaves 207 multi-row projections. `--h12-timing` repeats
the prompts. Despite the historical flag name this mode uses `_ANEClient`.
Each process retains its four programs and serializes IOSurface reuse.
Include row count in bundle names to avoid stale programs across rebuilds.
Each new phone process may consume four private ledger entries even when
the system has cached a compilation. The 24-attempt limit still applies.

On SE 2 the 32-row smoke test matched 18,432 values exactly. Forced decode
used 1,680 successful evaluations (210 × 8), with 1,325 direct completions
captured by syslog for that PID. All eight greedy IDs matched CPU. Decode
fell to 6.05 tok/s vs 51.69 on CPU, so it remains opt-in. At 32 rows per
request, median warm pp128 was 181.70 vs 397.15 CPU on SE 2 and 679.11
vs 292.27 on M1. Both matched 72 positions. These are short local trials.

With 128 rows per request, median warm pp128 (four passes) rose to
542.51 vs 232.17 CPU on SE 2 and 1578.71 vs 306.22 CPU on M1. Both matched
72 token positions. The SE 2 reported 1,863 evaluations over nine prompts;
syslog captured 1,723 direct completions from the same PID. CPU performance
varied between runs. The standalone M1 H13 HWX test using `net`, QoS 25 and
`probe/precompiled.json` (performance stats mask 15) failed at stage 4,
code 57, underlying status 23. The working runtime still requires Apple
to compile the graphs.

Tested: iPhone SE 2 (A13), iOS 18.0, public Core ML fixed-weight path.
The private path on iPhone 15 (A16) still needs device validation.

For the iPhone 15 (`iPhone15,4`, iOS 18+) configure the iOS probe with
`ANECIR=ON TEST_MIL=ON IR_ROWS=128 PROBE_DIR="$PROBE_DIR" bash ios/build.sh`.
Use `--throughput` for MIL and relaunch with `--throughput --anecir`
for H15 Espresso. The choice is fixed per process. Each run compares
CPU with ANE prefill and CPU decode (128 prompt tokens, 64 decode steps,
one cold and three warm passes). Allow four private compilation attempts
per launch under the existing shared ledger. No automatic backend retry.
The four source graphs passed offline H15 compilation on Mac.
On iPhone SE 2 (`iPhone12,8`, A13), iOS 18.0's `ANECompilerService`
reported `MIL is only supported for H13+ ANE architectures.` The app and
runtime skip private MIL compilation on this device. This restriction applies to
the private MIL path; it does not imply that the phone has no ANE.

## Compiler check without a phone

Run from the FreeANE root on Apple silicon with Xcode and `uv`:

```sh
uv run --no-project --python 3.12 --with coremltools==9.0 python ios/probe/check.py
```

This creates synthetic weights and a fresh `.ci/probe/` subdirectory.
The compiler helper uses the Mac's private `ANECompiler` with explicit
`h12` and `h13` targets. These are comparison targets, not a query of the
phone's hardware. No generated HWX is loaded or sent to a device.
Simulator cannot reproduce the phone's ANE, firmware or compiler service.

Results on M1, macOS 27.3.1, Xcode 27.1:

| Input | h12 | h13 |
|---|---|---|
| FreeANE MIL 1.3, `ios18` or `ios16` function | InvalidMILProgram | compiled |
| Espresso two-input matmul, 32 rows, all four SmolLM2 projections | compiled | compiled |
| Espresso 1×1 convolution, fixed 576×576 FP16 weights, 32 rows | alignment error | compiled |
| Same convolution, 128 rows | compiled | compiled |

The older path is Core ML `neuralNetwork` → `coremlcompiler` with ML Program
upgrades disabled → Espresso → `net.plist` → `ANECCompile`. The check verifies
two FP16 IR inputs, a matrix multiply and the emitted HWX header (subtype 3
or 4). Separately it runs the Core ML model with float32 I/O on the **Mac**,
checks the CPU and CPU+ANE configurations against NumPy and prints the
preferred device. The model uses values exactly representable in FP16.
The Mac plan, numerical checks and offline compilation do not prove that
the iOS 18 service accepts this IR or that A13 executes it.

## SE 2: public Core ML and SmolLM2

Use the matching adapter revision below. Run the `PROBE_DIR=... bash
ios/build.sh` command printed by the compiler check, then open
`.ci/phone-probe/FreeANEPhone.xcodeproj` and sign as below. This build
substitutes a Core ML runtime for the private backend. It never loads a
standalone HWX. Transfer the checked GGUF to Documents as described below.

On the SE 2, the two-input **Core ML baseline** produced correct values
but Espresso reported CPU fallback. The **fixed projection** used the ANE.
The first three buttons use fixed FP16 weights as 1×1 convolution kernels.
Each input channel holds one feature across 128 positions. Unused rows
are zero padded; input and output at the Core ML boundary are FP32.

| Button / launch argument | Physical iOS 18.0 result |
|---|---|
| Fixed FP16 matmul / `--fp16` | 32×576×576, relative L2 error 0.0343% |
| GGML fixed MUL_MAT / `--ggml` | Same error, 18,432 outputs checked |
| SmolLM2 CPU vs hybrid / `--coreml-smollm` | Eight greedy IDs matched, seven successful ANE requests |

For the 14-token prompt, only block 0's Q, K, V, attention output, gate,
up and down projections are offloaded. Blocks 1–29 and decode use the CPU.
Both runs returned `378 808 8057 1863 436 8057 281 3275`. The device log
showed seven `ANEProgramProcessRequestDirect() status=0x0` events in the
inference process. Plan preference alone does not establish execution.
The app checks each projection against a separate CPU dot product with
a 1% relative L2 limit (worst observed 0.3443%). The synthetic test also
checks each value within one FP16 ULP; exact equality failed on A13.
These include correctness checks and are unsuitable for timing.

The app builds each fixed model from protobuf framing generated on the
Mac plus the actual GGUF tensor bytes on the phone. It caches compiled
models by shape and weight digest, limits in-memory models to eleven
(one smoke test plus ten projections), reserves at most 12 compilation
attempts in `Library/coreml-attempts` and requires 4 GiB available for
new compiles. Avoid sweeping all layers: each different weight requires
its own compiled model. The app cannot bound the system compiler cache.

### H12 experiments

Launch with `--h12-decode` for block 0 through seven decode steps (56
successful ANE requests including prefill), or `--h12-ffn` to also offload
block 1 gate, up and down (80 predictions). Both matched the default CPU
tokens. The latter passed per-projection checks with worst relative L2
0.3986%; 69 hardware completions were captured during that run.

Adding `--h12-timing` skips the reference dot products. With `--h12-ffn`
the SE 2 logged 80 successful direct requests and matched tokens again.
CPU vs hybrid tok/s: 143.75 vs 11.32 prefill, 50.36 vs 28.21 decode.
One short trial, CPU first, compiled files cached but first-use model
loading and plan inspection included. Decode pads one row to 128.

Append `--h12` to the offline check for a row sweep. Fixed 576-square
convolution compiled for 64, 96, 128, 160 and 256 rows. At 32 the compiler
reported 8 channels × 2 bytes failing 64-byte alignment. This does not
establish a general row multiple. Dynamic 128 also compiled offline.
See [coreml_to_ane_hwx](https://github.com/freedomtan/coreml_to_ane_hwx/tree/7e888f0103e551697e0cf03335f513e41be6bace/hwx_dump)
for parser references; its published register maps start at H13.

### Warm inference comparison

On iOS, first populate the compiled cache with `--h12-ffn`. Launch with
`--h12-ffn --h12-timing` for a cache-only run. Add `--prefill-only` to
leave decode on CPU. The first pass loads models and verifies placement
once per weight digest per process. Only compiled files survive relaunch.
Each pass clears KV memory, reusing the llama context and loaded models.
The app compares 72 greedy token positions, including four 128-token
prompts made by repeating the short prompt's IDs.

Run the same probe on Apple silicon macOS from the FreeANE root:

```sh
cmake -G Ninja -S ios -B .ci/m1 -DPROBE_DIR="$PROBE_DIR" \
  -DLLAMA="$HOME/llama-freeane-ios" -DCMAKE_BUILD_TYPE=Release
cmake --build .ci/m1 --target FreeANEPhone
.ci/m1/FreeANEPhone "$GGUF" --h12-ffn --h12-timing
```

Set `PROBE_DIR` to the absolute offline output directory and `GGUF` to the
verified F16 file. The Mac uses the build directory for its own cache.
Two CPU threads, CPU first, ten fixed projections, four warm passes per
length. Medians in tok/s, decode measured after the 128-token prompt:

| Device | Path | pp14 | pp128 | decode |
|---|---|---:|---:|---:|
| SE 2 | CPU | 204.22 | 240.60 | 53.69 |
| SE 2 | Hybrid | 172.77 | 280.28 | 29.68 |
| M1 | CPU | 265.12 | 279.44 | 132.28 |
| M1 | Hybrid | 225.62 | 281.62 | 49.64 |

All tokens matched. SE 2 first hybrid pp14 was 10.73 tok/s including
981 ms load and 191 ms plan inspection. Logs for this PID captured 719
successful direct requests for 720 predictions. In a separate prefill-only
run, 90/90 were captured; SE 2 pp128 was 359.99 hybrid vs 362.82 CPU.
Absolute rates varied widely across runs. These short samples include CPU
work in all 30 blocks and cannot isolate ANE peak speed.

With the `--h12` offline sweep, launch `--coreml-matmul --wide` to check
128-row dynamic weights. SE 2 preferred CPU again. A separate M1 load
test of the H13 dynamic HWX with key `net` and QoS 25 failed at stage 4
(error 57, underlying status 23). Neither result establishes a usable
dynamic path. `h12.projection576` in the ANE research branch generates
only the fixed projection task section; it omits the container and weights.

References: [Apple's model format comparison](https://apple.github.io/coremltools/docs-guides/source/comparing-ml-programs-and-neural-networks.html),
[Koan-Sin Tan's Espresso compiler workflow](https://github.com/freedomtan/coreml_to_ane_hwx),
[allbilly/ane offline MIL compiler](https://github.com/allbilly/ane/blob/main/gpt2/training/dump_hwx.m)
and [Apple's compute plan documentation](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n).

## Private runtime

The original three tests use Apple's private AppleNeuralEngine
compiler and runtime, IOSurface, and the system driver. No custom iPhone
driver or firmware is involved. Private APIs can change, return permission
errors, or be unavailable. Use development signing on a research device only.
Do not submit this app to the App Store.

## Build and run

Use full Xcode with the iPhoneOS SDK, CMake 3.24+, and the matching
`allbilly/llama.cpp` at
`f311e85610de69f842214bb16b9fb3f426faf53e` (`freeane-fea/h12`). The adapter uses `vm_region_64`
because the iPhone SDK rejects `<mach/mach_vm.h>`.

For the private MIL build only:

```sh
BUNDLE_ID=your.unique.bundle.id bash ios/build.sh ~/llama-freeane-ios
open .ci/phone/FreeANEPhone.xcodeproj
```

The script verifies an unsigned Release build. In Xcode select the
FreeANEPhone target, enable automatic signing, choose your development team,
select the connected phone with Developer Mode enabled, and run the
FreeANEPhone scheme. Use Release for timings. No private entitlements are
requested. A successful build does not establish runtime access.

1. Tap **FP16 matmul**. Check all 32×576 outputs and at least one submission.
2. Tap **GGML MUL_MAT**. Check the same projection through the linked GGML backend.
3. In Finder Files, transfer the existing `SmolLM2-135M-Instruct-F16.gguf`
   from the hardware CI cache into FreeANEPhone's Documents folder.
   Tap **SmolLM2 CPU vs ANE**. The app verifies the CI SHA-256, loads one
   model at a time, and compares eight greedy token IDs. The CPU pass disables
   FreeANE placement and requires zero submissions. The ANE pass requires
   at least 203 submissions (29 complete layers × 7 projections). The last
   layer can prune to one token. Single-row decode stays on CPU.

Keep the phone unlocked and the app foregrounded. Record OS build, device,
submission count, tokens and Xcode logs for each test. Stop after any error.
Monitor memory pressure on the SE 2. The test excludes Metal, quantization,
and exhaustive operator sweeps.

## Storage precautions

The iOS runtime allows only four SmolLM2 `(N,K)` pairs and one 32-row tier.
Weights are runtime inputs, so changing layers does not produce new MIL.
Compilation requires 4 GiB available and reserves one of 24 attempts in
`Library/freeane-attempts` before each compile, including failed attempts.
The app removes its own staging directories during normal teardown.
The OS compiler cache is outside the app's control; these limits cannot
guarantee a byte cap or reclaim OS files. Do not automate retries, erase
the ledger, or reinstall to reset it. Check device storage between trials.

## Credit

[ngxson's llama.cpp PR #31969](https://github.com/ggml-org/llama.cpp/pull/31969)
and its [runtime source](https://github.com/ggml-org/llama.cpp/blob/a45d7d2e0bf74fb825d02eed1a6fd5d7c0f2f812/ggml/src/ggml-ane/ggml-ane-runtime.m)
informed the iOS SDK header choice, private runtime approach and compile
storage precautions. That PR credits [maderix/ANE](https://github.com/maderix/ANE).
The implementation here adapts FreeANE's existing macOS runtime. PR results
on the SE 3 do not establish compatibility or performance on either target.
