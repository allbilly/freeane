# Coreglass for FreeANE profiling

Evaluated 2026-12-30 against upstream `main` at
[`c9f19d1`](https://github.com/joshuaswarren/coreglass/tree/c9f19d1c356a8d61505837141b588ace5465fb52).
Coreglass is **not installed and not hardware-tested on this T8103**; nothing
below is a measured FreeANE result.

## Verdict

Coreglass is a Python profiling and visualization tool for Apple Silicon
under Linux: a read-only 10 Hz sampler, a marked-workload probe runner, and
a frame/JSON/Markdown reporter with provenance (`measured`, `replay`,
`modeled`, `demo`). It is **not** an ANE driver, HWX compiler, FreeANE
library, or baseline gate. Its value for FreeANE is host-side attribution
and a specification for ANE busy-time instrumentation — not a replacement
for `build/chain_probe`, `scripts/ci_fused.py`, or `scripts/whisper_profile.py`.

## How it helps

### 1. Read-only preflight and busy gating

`coreglass doctor` (alias `probe`) reuses the `hosts` preflight: it checks
whether an `accel` device is bound, whether `/dev/accel/accel*` is
read-write for the user, whether `ane_stats` is readable, and whether
`ane-run` exists, and prints the capture command for each backend. This is
the same *shape* as FreeANE's checks, but it does not prove health:
a bound device and a readable node are true while wedged, exactly as with
the decode-only probe. The baseline gate stays mandatory:

```sh
FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit
# required: output: 0 bad of 18432
```

`coreglass run` also refuses a busy target (held GPU lock, load1 ≥ 0.5,
or a process matching `busy_patterns`), and records step times, exit
codes and preflight state in a `.run.json` manifest. That is a useful
second gate against concurrent ANE processes — FreeANE's policy is stricter
(one ANE process at a time, stop on the first fault, never retry a failed
submit), and Coreglass's load gate alone does not enforce it.

### 2. Host-side attribution during a gated FreeANE run

`coreglass live` streams per-core CPU load, cluster clocks, power rails,
temperatures, disk and kernel warnings, and marks (`m`) at 10 Hz without
root. `coreglass run` + `coreglass phases` add per-phase means and token
timings for the step it drives. Use it as an observer, not a driver:

```sh
git clone https://github.com/joshuaswarren/coreglass ~/src/coreglass
uv tool install ~/src/coreglass
coreglass doctor local          # read-only; expect "no ane_stats" here
coreglass live local           # observer only; no submissions
# in another terminal, run a gated FreeANE benchmark, e.g.
#   FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit
#   bash scripts/whisper-tiny-asahi.sh registers
```

The ANE step (`ane_cmd`) loops the given command under `gpu_lock` and an
optional `ane_lock` flock. Do **not** point it at a FreeANE submit loop
until stop-on-first-fault behaviour is verified: a loop that retries a
failed submit violates this repo's wedge rules. `live` plus a manually
run, internally gated benchmark is the safe first use.

### 3. A specification for ANE busy time (the main gap)

On this machine `/sys/class/accel/accel0/device/` has **no `ane_stats`
file** (verified 2026-12-30), so Coreglass's ANE busy row reports why the
data is missing rather than measuring it. The producer contract in
Coreglass's `docs/DESIGN.md` is the design reference for closing that gap
in the Asahi driver: a read-only `ane_stats` file with cumulative
`busy_ns` (submit-to-completion) and `jobs`, plus a debugfs ring

```
seq submit_ns start_ns end_ns tasks rc [tmst [aux]]
```

newest first. That splits what FreeANE currently measures as one wall
time into ANE exec, in-driver dispatch, and the host gap between
submissions — the same distinction `docs/performance.md` needs when
separating dispatch overhead from tile time. Acceptance in the contract:
`ane_busy ≥ 0.9` in the ANE phase and `≤ 0.05` when idle, `busy_ns`
advancing by no more than wall time, and no measurable decode overhead.
Implementing it is driver work; Coreglass consumes the interface unchanged.

### 4. `xray` receipt analysis — with an adapter still needed

`coreglass xray` parses `ane-run --time` / `--time-raw` summaries and
HWX/`mil-hwxc` compile statistics, flagging tails (p99 > 1.5× median),
first/second-half drift, and throughput headroom. FreeANE's
`chain_probe` and `ci_fused.py` output does not match that format, so
there is no plug-in: an adapter must emit `exec ms over N calls` summaries
or a FreeANE timeline export. `coreglass ggml_timings` likewise only
reads `GGML_VK_PERF_LOGGER` Vulkan timings, which FreeANE's Linux
ANE/CPU path does not produce.

## What it does not do

- No ANE submission, compilation, or FreeANE API; no Whisper or
  speculative-decoding support.
- Its `ledger` suite is MLX/oMLX/GPU-specific, not a FreeANE CI
  replacement; FreeANE's alternated CPU/ANE ratio gating in
  `docs/performance.md` remains the regression policy.
- The ANE timeline ring dump needs `sudo sh -c 'cat ...'` on the target
  (debugfs is root-only); on this machine `sudo -n true` requires a
  password, so treat ring capture as a manual step, not automation.
