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

## After you open the pull request

Hosted CI runs on pushes and pull requests. Pushes to any branch in
`allbilly/freeane`, including `main`, are eligible for hardware testing after
the hosted jobs pass. Pull requests, fork pushes, tags and branch deletions do
not request hardware.

The hardware workflow verifies the required reviewers and requests one
approval for the selected platforms. Review the FreeANE commit, the resolved
llama.cpp commit and any changes to the branch's workflows or scripts before
approving; the self-hosted runners execute code from that commit. A manual
`build` dispatch on any branch can select `asahi`, `macos` or `both` and supply
a full `llama_commit` SHA. Dispatch `hardware` to request approval directly
without hosted builds. Only a default-branch manual run can save the selected
platforms' performance baselines after all tests pass; push runs never replace
baselines. Review the branch's workflow and scripts before saving because the
baseline persists on the self-hosted runner.

Merge only a commit that passed the required hardware checks. If you rebase or
change the branch, the new commit needs another hardware run and approval.
