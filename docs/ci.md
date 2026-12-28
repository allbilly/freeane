# FreeANE build and hardware CI

Use the `freeane-pr1` branch of `allbilly/llama.cpp`. From the FreeANE root:

```sh
bash scripts/ci_build.sh
bash scripts/ci_build.sh shared
CXX=clang++ bash scripts/ci_build.sh sanitize   # Linux ASan + UBSan
bash scripts/ci_llamacpp.sh ~/llama.cpp --build-only
bash scripts/ci_static_ggml.sh ~/llama.cpp
bash scripts/ci_llamacpp.sh ~/llama.cpp         # physical ANE required
```

The final command needs Python 3.9+, curl, `hf` for uncached weights and, on Linux, taskset with CPUs 4-7
available. It builds both linked and dynamically loaded GGML backends, requires
successful `MUL_MAT` and real device submissions, and verifies the checksum of
the pinned SmolLM2-135M-Instruct F16 model. It compares eight-token greedy
completion text against a CPU-only plugin directory, runs three alternated
pp512 and tg128 rounds for each backend with `cpufreq`/thermal/load logging,
and ranks configurations fastest-first within each test by median tokens/s.
The summary compares each median to the CPU-only median for that test.
`tg128` includes both default CPU decode and a separate forced NPU run.
Samples and CV remain in the logs. Timings are informational; a warning is
emitted when 1-minute host load reaches 3.0. Logs and raw results go to
`.ci/results/`. Operator tests force single-row offload and check F16-only
coverage. A dedicated WikiText-2 step runs before GPU setup using the default
decode policy, the same binary and separate CPU and ANE plugin directories.
It reports both perplexity estimates and uncertainties over 4 × 512 tokens.
CI fails on missing or duplicate results, missing ANE submissions, or
`abs(FreeANE PPL - CPU PPL) / CPU PPL > 1%`. After `--build-only`, rerun
this comparison independently with `python3 scripts/ci_hardware.py --ppl`.
On Linux, the hardware workflow also runs sanitized
(`ASan`/`UBSan`) hardware CTest cases and collects system diagnostics.

## Whisper transcription

Following FreeRKNPU `ci/improve` (`2242500`), the candidate job resolves
`ggml-org/whisper.cpp` master once before approval. macOS and Asahi build
that exact revision with its own GGML and CPU backend. The second run loads
the selected llama.cpp adapter from `.ci/dl/bin` via `GGML_BACKEND_PATH`.
No source changes to Whisper or extra GPU plugins are required.

After `bash scripts/ci_llamacpp.sh ~/llama.cpp --build-only`, run:

```sh
git clone --depth 1 https://github.com/ggml-org/whisper.cpp .ci/whisper.cpp
python3 scripts/ci_whisper.py
```

The test uses the upstream `samples/jfk.wav` and SHA-256-verified `ggml-base.en.bin`
from `ggerganov/whisper.cpp` revision `5359861c739e955e79d9a303bcbc70fb988958b1`
in the Hugging Face cache. Install `hf` for the first download. Each run has
a 120-second timeout and must match the reference words after ignoring case
and punctuation. CPU must run without FreeANE; the hybrid run must load the
expected plugin and report positive device submissions. Logs and transcripts
are saved under `.ci/results/whisper*`. The summary reports encode, batched
decode (when available) and total time for one four-thread run per backend.
There is no speed threshold.

## GPU reference

Hardware runs require Metal on macOS or Mesa Honeykrisp on Asahi Linux.
Linux hardware runs check Vulkan headers, the loader and `glslc` before
building FreeANE or running WikiText-2. Run `bash scripts/ci_check_vulkan.sh`
to check these dependencies separately. On Fedora Asahi, install them with
`sudo dnf install vulkan-loader-devel vulkan-headers glslc mesa-vulkan-drivers`.
The runner account needs access to the GPU render
node. Hosted build-only jobs skip GPU compilation.

The GPU plugin is built separately from the same llama.cpp revision. All
three backends use the same `llama-bench` executable with separate plugin
directories. The GPU row requires an Apple M1 device, all 31 layers offloaded
and Flash Attention enabled. Missing GPU support fails the hardware run.
Greedy completion and perplexity still compare CPU and FreeANE only.

## macOS public API comparison

The macOS hardware job also runs `python3 scripts/ci_apple.py` after
`ci_bench.sh`. It requires Apple silicon, macOS 27+, the macOS 27 SDK,
Swift and `uv`. The first run needs network access for Python 3.12 and
the exporter packages. No additional model weights are needed.

The exporter creates FP16 `lhs @ rhs.T` graphs with two runtime inputs
using Core ML Tools and [Core AI PyTorch Extensions](https://apple.github.io/coreai-torch/).
The Swift bridge uses Core ML `.cpuAndNeuralEngine` and
[Core AI](https://developer.apple.com/documentation/coreai) with a Neural
Engine preference. Both permit fallback. A prediction count proves the
framework was called; it cannot certify ANE residency. The matmul table
reports `MLComputePlan`'s preferred device for each Core ML operation.
This is a scheduling preference rather than a hardware trace. The inherited
GGML `device submissions` counter counts predictions in these test plugins.

The benchmark relinks a copy of the same GGML adapter object with a
CI-only implementation for SmolLM2 projection sizes. The installed runtime
and normal plugin stay unchanged. All paths use the same checked F16 GGUF,
llama.cpp executables, row scaling and FP32 outputs. Only the eligible
matrix products change; the rest of the model stays in llama.cpp.
Single-row offload is forced for all three paths so `tg128` exercises
each API. The standard CPU decode result remains in the main table.

Prepared matmul latency includes input and output handling, and the public
paths include the synchronous wait for Swift inference. Model export,
compilation and first prediction are outside the timed loop. The summary
ranks medians of three trials by workload; speed ratios above 1 favor
the measured API. A warning marks a coefficient of variation above 10%.
Incorrect greedy text, missing predictions and invalid
samples fail the job. Raw logs and `apple-api.md` are in `.ci/results/`.

### Phase probe for the first losing shape

`32x576x576` is the first shape to win on: Private trails the Core ML CPU
plan (168.05 vs 119.07 us/call in run #33) while the 512-row shapes are
already fastest. `bash scripts/ci_phase_probe.sh` (macOS only) builds a
separate prefix with `-DFREEANE_PHASE_PROBE=ON` and runs only
`prepared:32x576x576` (1024 calls x 3 trials). It logs per-chunk
`scale` (IOSurface lock + `scale_row`), `eval` (`evaluateWithQoS`) and
`undo` (read + `undo_row`) nanoseconds to stderr; `scripts/phase_probe_analyze.py`
reports median phase times and shares. The default build never defines
`FREEANE_PHASE_PROBE`, so runtime inference is unchanged. Fix one shape
first, then re-measure the other 32-row shapes for generalization before
touching `pp512`.

## Device requirements

Linux scans `/sys/class/accel/accel*` for `apple,t8103-ane`, checks the
opened character device against the sysfs major/minor pair and requires
DRM driver `ane` with major version 0. This identifies the tested driver
family; the private submit ABI has no separate capability negotiation.
The runner needs read/write access to the corresponding `/dev/accel/accelN`.
Run only one ANE client at a time.

On macOS, use native ARM64 with Apple Command Line Tools. The experimental
backend shares a compiled FP16 MIL matmul across plans with the same N, K
and row tier. Each plan keeps its own IOSurfaces per tier, so switching layers
does not require uploading the weights again. Private selectors and tensor layouts can change between OS
versions. Unsupported layouts or compiler failures cause preparation to fail.
On an Apple M1 MacBook Air running macOS 27.3, linked and dynamically loaded
GGML builds of the earlier F16/Q8_0 adapter passed 161 `MUL_MAT` cases and matched the CPU 8-token greedy
completion of SmolLM2-135M-Instruct F16; the matrix unit tests and C example
also passed on ANE hardware.

## GitHub Actions

Hosted jobs check formatting/shell syntax (`scripts/ci_format.sh`), build static
and shared libraries on ARM64 Linux (`g++` and `clang++`) and macOS, test
installed C and C++ consumers, and compile both GGML configurations against one
resolved llama.cpp SHA. Linux also runs discovery tests, mocked allocation,
mapping and submission failures without a device, and `ASAN_OPTIONS`+`UBSAN_OPTIONS`
on sanitized hardware tests.
Publish the adapter branch before enabling integration CI. For `allbilly/freeane`,
configure the `hardware` environment with required reviewers, and restrict
isolated self-hosted runners to the trusted hardware workflow. Use the labels
`self-hosted`, `ARM64` and either `freeane-asahi` or `freeane-macos`.
Branch pushes request both runners after hosted checks pass. Pushes and pull
requests changing only Markdown or `docs/` skip CI. Pull requests use hosted
infrastructure only. Hosted builds check the pinned baseline and the rolling
adapter, deduplicated by SHA. Review all revisions before granting the single
hardware approval. Both runners use the same commits and run a separate
baseline `MUL_MAT` check when the revisions differ. The combined push status
is `hardware / both boards`. Manual runs of `hardware` on the default branch
can select `asahi`, `macos` or `both` and override the adapter SHA.

The daily compatibility job checks the rolling adapter until `FREEANE_RELEASE_SHA`
is set to a full runtime commit, then checks that release against upstream
llama.cpp master. Enable the optional staged-tree checks locally with
`git config core.hooksPath .githooks`.
