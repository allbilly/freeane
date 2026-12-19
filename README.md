# FreeANE

C API for prepared FP16 matrix multiplication on Apple silicon. CMake selects
the platform implementation. Both build `libfreeane.a` without Python, `ane.so`
or a third-party ANE SDK. Use one device per process and one process at a time.

## macOS (experimental)

Use native arm64 with Apple Command Line Tools and CMake. FreeANE loads the
private `AppleNeuralEngine.framework` directly, compiles an FP16 MIL matmul
per shape, and passes activations, weights and results via IOSurfaces. Changing
layers with the same shape updates the weight surface. Private selectors and
tensor layouts can change between OS versions. Unsupported layouts or compiler
failures cause preparation to fail. This path still needs macOS hardware validation.
Private APIs are unsuitable for Mac App Store distribution.

## Asahi Linux

The static library talks to the Linux ANE driver directly through buffer and
submission ioctls.
It targets base M1 (T8103) and requires the Asahi `ane` kernel module and firmware.

Check that `/dev/accel/accel0`
is readable and writable. FreeANE checks for `apple,t8103` in the device tree
and an `ane` driver binding for `accel0` in sysfs.
On a machine with the driver installed, `sudo modprobe ane`
loads it.

## Build and test on either platform

```sh
cd ~/freeane
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build
```

## llama.cpp CI

Use the `freeane` branch of `allbilly/llama.cpp`. From the FreeANE root:

```sh
bash scripts/ci_build.sh
CXX=clang++ bash scripts/ci_build.sh sanitize   # Linux ASan + UBSan
bash scripts/ci_llamacpp.sh ~/llama.cpp --build-only
bash scripts/ci_llamacpp.sh ~/llama.cpp         # physical ANE required
```

The final command needs Python 3.9+, curl and, on Linux, taskset with CPUs 4-7
available. It builds both linked and dynamically loaded GGML backends, requires
successful `MUL_MAT` and real device submissions, and verifies the checksum of
the pinned SmolLM2-135M-Instruct F16 model. It compares eight-token greedy
completion text against a CPU-only plugin directory and reports three pp512
and tg128 trials plus medians for each backend. Timings are informational.
Logs and raw results go to `.ci/results/`.

Hosted jobs build on ARM64 Linux and macOS, run the device-independent API
test, and compile both GGML configurations against one resolved llama.cpp SHA.
Publish the adapter branch before enabling integration CI. For `allbilly/freeane`,
configure the `hardware` environment with required reviewers, and restrict
isolated self-hosted runners to the trusted hardware workflow. Use the labels
`self-hosted`, `ARM64` and either `freeane-asahi` or `freeane-macos`.
Default-branch pushes request Asahi hardware after hosted checks pass.
Manual runs on the default branch can select macOS. Review both commit SHAs
before approval. Pull requests run only on hosted infrastructure.

## Library details

The Linux driver code adapts [qwen3.c/ane](https://github.com/allbilly/qwen3.c/tree/9735730e5ed88e8d3d7544a5da18ac48e942d395/ane).
See `LICENSE.qwen3.c` and `src/template-provenance.json` for the original license
and the origin of the embedded register template.

See `include/freeane.h` and `tests/matmul.cpp`. Link with `freeane::freeane` after
`find_package(freeane CONFIG REQUIRED)`. Prepare row-major `[N,K]` weights once,
then run `[M,K]` float inputs in batches of up to 32 rows internally. Input and
output buffers must be disjoint. N and K
must be multiples of 32, N in 192..16384 and K in 192..4096. On Linux dimensions below
768 are zero-padded internally. On macOS N is limited to 4096 and N*K to 8388608.
The library scales
each row by a power of two before FP16 conversion and reverses that scaling on
output. Expect rounding differences. Free plans before closing the device; never
destroy a plan or device while in use.
