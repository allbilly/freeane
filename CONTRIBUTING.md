# Contributing to FreeANE

Keep the C API usable from an installed package. Document any new return
values and ownership rules in `include/freeane.h`. Include licenses for
third-party code. Keep generated binaries, models and device captures out
of the source tree.

On ARM64 Linux or macOS, run `bash scripts/ci_build.sh` and
`bash scripts/ci_build.sh shared`. These build, install and exercise both
C and C++ consumers without an accelerator. On Linux also run
`CXX=clang++ bash scripts/ci_build.sh sanitize`. For numerical changes use
the [ORACLE simulation](docs/simulation.md) and add a CPU comparison.

For M1 command changes, explain the register fields and check the command
fingerprints before running hardware. Report the tested device, kernel,
shapes and [llama.cpp integration](docs/ci.md) results. Identify untested
platforms explicitly. Run `git diff --check` before submitting.
