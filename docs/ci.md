# FreeANE build and hardware CI

Use the `freeane` branch of `allbilly/llama.cpp`. From the FreeANE root:

```sh
bash scripts/ci_build.sh
bash scripts/ci_build.sh shared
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

## Device requirements

Linux scans `/sys/class/accel/accel*` for `apple,t8103-ane`, checks the
opened character device against the sysfs major/minor pair and requires
DRM driver `ane` with major version 0. This identifies the tested driver
family; the private submit ABI has no separate capability negotiation.
The runner needs read/write access to the corresponding `/dev/accel/accelN`.
Run only one ANE client at a time.

On macOS, use native ARM64 with Apple Command Line Tools. The experimental
backend compiles an FP16 MIL matmul per shape and passes activations, weights
and results via IOSurfaces. Changing layers with the same shape updates the
weight surface. Private selectors and tensor layouts can change between OS
versions. Unsupported layouts or compiler failures cause preparation to fail.

## GitHub Actions

Hosted jobs build static and shared libraries on ARM64 Linux and macOS,
test installed C and C++ consumers and compile both GGML configurations
against one resolved llama.cpp SHA. Linux also runs discovery tests and
mocked allocation, mapping and submission failures without a device.
Publish the adapter branch before enabling integration CI. For `allbilly/freeane`,
configure the `hardware` environment with required reviewers, and restrict
isolated self-hosted runners to the trusted hardware workflow. Use the labels
`self-hosted`, `ARM64` and either `freeane-asahi` or `freeane-macos`.
Default-branch pushes request Asahi hardware after hosted checks pass.
Manual runs on the default branch can select macOS. Review both commit SHAs
before approval. Pull requests run only on hosted infrastructure.
