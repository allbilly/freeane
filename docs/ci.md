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
It reports both perplexity estimates and uncertainties over 100 × 512 tokens.
CI fails on missing or duplicate results, missing ANE submissions, or
`abs(FreeANE PPL - CPU PPL) / CPU PPL > 1%`. After `--build-only`, rerun
this comparison independently with `python3 scripts/ci_hardware.py --ppl`.
On Linux, the hardware workflow also runs sanitized
(`ASan`/`UBSan`) hardware CTest cases and collects system diagnostics.

## GPU reference

Hardware runs require Metal on macOS or Mesa Honeykrisp on Asahi Linux.
Install Vulkan development headers, the Vulkan loader, `glslc` and the Mesa
Vulkan driver on the Asahi runner. Its account needs access to the GPU render
node. Hosted build-only jobs skip GPU compilation.

The GPU plugin is built separately from the same llama.cpp revision. All
three backends use the same `llama-bench` executable with separate plugin
directories. The GPU row requires an Apple M1 device, all 31 layers offloaded
and Flash Attention enabled. Missing GPU support fails the hardware run.
Greedy completion and perplexity still compare CPU and FreeANE only.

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

Hosted jobs check formatting/shell syntax (`scripts/ci_format.sh`), enforce
clang-format 18 on changed C, C++ and Objective-C++ lines when a base SHA
is available (`FORMAT_BASE=origin/main bash scripts/ci_format.sh`), build static
and shared libraries on ARM64 Linux (`g++` and `clang++`) and macOS, test
installed C and C++ consumers, and compile both GGML configurations against
the resolved llama.cpp SHA and a pinned compatibility SHA (deduplicated when
equal). The rolling Linux build installs static GGML and links a downstream
consumer. A daily scheduled build checks compatibility without requesting
hardware. Linux also runs discovery tests, mocked allocation,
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
