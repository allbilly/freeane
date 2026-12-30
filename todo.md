# Asahi todos

Register field layouts are candidate-decoded and pending Asahi hardware
proof (see `docs/h13g-linear.md`). Hardware semantics are unproven
until mutation tests pass. Keep all unwritten bits `0` in production.

Status as of 2026-12-30 (kernel `7.3.8+`): the explicit Tiny.en register
path passed 80/80 strict vectors and the native build passed 24/24 CTests.
The [Whisper guide](docs/whisper-dispatch.md#m1-asahi-tinyen-validation)
distinguishes the automatic hybrid from the optimized register run.
The chained-head wedge was resolved. Follow the [recovery procedure](docs/ane-recovery.md)
and check the baseline before each hardware experiment.

## Speculative decoding

- [x] Compare greedy and prompt lookup on SmolLM2 and inspect the five
      Apple HWX programs. See [paired results](docs/m1-speculation.md).
- [ ] Test a broader prompt set before selecting a verification width.
      Evaluate a learned draft with its matching target separately.

## Prerequisites

- [ ] Authorized Asahi M1 Linux access (dual-boot or remote runner)
      plus a privileged recovery path; record kernel and FreeANE commit.
      Access present (`/dev/accel/accel0`, `apple,t8103-ane`). A wedge is
      recovered by platform unbind/bind (proven 2026-12-30, no reboot);
      `modprobe -r` fails on refcount 1, and installing a new `.ko` still
      needs a reboot. Unbind/bind and new-module installs need sudo, which
      requires a password on this machine.
- [x] Recovery procedure first: unbind/bind recovery, reboot fallback,
      `/dev/accel` health check. Documented in `docs/ane-recovery.md`;
      execution still needs sudo.
- [x] Baseline gate: `chain_probe 1 --submit` passes exactly (`bad=0`)
      before any mutation. Passed 2026-12-29 on kernel `7.3.8+` at
      FreeANE `7a1b9e1` (submit 0.068 ms, 0 bad of 18432, after reboot);
      later passes on the installed instrumented `8213e57` driver after
      unbind/bind recovery. `reg_probe` identity submit also passed
      (guard ok). See `docs/ane-recovery.md`.

## Offline work completed (no hardware submissions)

- [x] ORACLE simulation CTest build: 18/18 pass
      (`cmake -DFREEANE_BACKEND=ORACLE -DFREEANE_H13G_SEGMENTS=ON`,
      `ctest --test-dir .ci/oracle`). The 4 `hardware-*` tests in the
      HW build need a live driver and are not run while wedged.
- [x] `reg_probe` offline ladder (decode-only, simulation build):
      `0x002c` input/output (incl. `0x26`/`0x36` patch-cap values),
      `0x0028` input, `0x0030` input (`0x1`, `0x200`), L2 `0x4824`
      matrix/output all re-decode as single-word changes; `0x0028`
      on the output task is refused as structural; `--submit` is
      blocked in the non-HW build (exit 2). No field is promoted:
      hardware proof still requires the ladder on Asahi.
- [x] Docs audit applied: `whisper-dispatch.md` (stale
      "register segments remain experimental" wording and the superseded
      `55.23 ms` / `51.77/137.56 ms` figures removed; current status is
      the 80/80 strict result in the header above),
      `decode.md` split shares corrected to the patch's 70/50/40%
      host rule, `performance.md` KernelDMA threshold corrected
      `M > 8` → `M > 32`, `whisper-parity-plan.md` clarified that
      `--parity` checks only the graph reference in one round.
- [x] Offline FP16 Q/K precision simulation (NumPy, unit-normal
      activations): median Q·K dot error 0.03%, p99 1.8% (near-
      cancellation amplification); median softmax-probability error
      0.05%. The head program's score scaling is not visible in the
      decoded tasks (all `HALF_ONE`), so the register-attention
      precision loss cannot be localized offline; hardware proof
      still required. No hardware experiment was run.

## Register naming / hardware proof (mutation, not disassembly)

- [x] Build `reg_probe` offline first: single-word overrides,
      re-decode refusal on structural change, guarded canary buffers,
      submission timeout/watchdog, CTest round-trip.
      `scripts/reg_probe.cpp` + `reg-probe-*` CTests pass offline
      (mutation, L2, structural refusal). Submission path is gated by
      `FREEANE_CHAIN_SUBMIT_CONFIRM=1` + `FREEANE_REG_BASELINE_OK=1`
      and uses a 4096-byte guard tail and SIGALRM watchdog.
- [ ] `0x002c` patch exponents and `0x0028` TileHeight/Overlap/Pads
      on the exact-dot chain program. Offline probe ready; hardware
      blocked on baseline gate.
- [ ] `0x0030` bits `[10:0]` on dumped Whisper QKV/FFN register
      programs (two-source PE). Hardware blocked.
- [ ] L2 `0x4824` signed stride on the chain program. Offline probe
      ready (`--task matrix --addr 0x4824`); hardware blocked.
- [ ] Stride-288 H=2/H=4 cross-swap (A/B compiler, C/D forced) after
      extending `h13g::linear` with patch-exponent/L2-stride overrides.
      Encoder extension done (`LinearOverrides`: Common `0x002c` on
      input/output, L2 `0x4824` on output; default bytes unchanged,
      `h13g-linear-bytes` passes). Cross-swap hardware blocked.
- [ ] `0x002c` patch-cap test: `0x26` (256) vs `0x36` (512) on
      dual-source PE — hard silicon limit or compiler heuristic?
      Hardware blocked.
- [ ] Interpret every mutation as: correct + same latency = redundant;
      correct + different latency = scheduling; incorrect = functional
      dependency; fault = invalid.
- [ ] Promote a field from "candidate" to "hardware-proven" only
      after the full ladder: decode CI → exact baseline → single-word
      mutations → zero-mel smoke → JFK `--strict` → 7-clip strict gates.

## Whisper speed parity (runtime, separate track)

### Detailed profile steps

Use the [Tiny.en build and benchmark](docs/whisper-dispatch.md#m1-asahi-tinyen-validation)
with `FREEANE_PROFILE=1` set at build time. For the explicit `registers`
run, extract both rounds with:

```bash
python3 scripts/whisper_profile.py \
  .ci/results/ggml-tiny.en-native-registers-1.log \
  .ci/results/ggml-tiny.en-native-registers--1.log \
  --register --csv registers-profile.csv
```

- [x] Collect a detailed macOS `blocks` timing profile. Done
      2026-12-29 on M1: `apple_attention_ms`/`apple_ffn_ms` timers
      added to the `__APPLE__` segment paths and parsed by
      `scripts/whisper_profile.py --blocks`; capture is
      `docs/results/whisper-macos-tiny-blocks.csv` (wall 83.23,
      encode 28.66, body 23.72, Apple attention 9.59, Apple FFN
      2.81, 6 host projections 6.63, GELU 2.34, LayerNorm 1.17,
      `--blocks --strict` max NRMSE 0.4098% over JFK + 4 extra
      clips). Host-attention control with the same build: wall
      125.60, encode 69.34, body 64.24, host attention 35.76.
- [x] Host-attention acceleration tested on Asahi — no gain; do not
      chase it. macOS host attention is faster: 35.13 ms total for
      4 blocks (8.78 ms/block; QK 2.11 + softmax 2.74 + AV 1.45
      per block) vs Asahi packed NEON 62.84 ms total (15.71 ms/block;
      QK 6.09 + softmax 2.36 + AV 6.12). The CSV `qk_avg`/`av_avg`
      values are summed over all 4 blocks by `whisper_profile.py`,
      so Asahi's per-block sub-timings must not be compared against
      those totals directly. The unpacked BLAS path (`HOST_UNPACKED`,
      tile 100 + `cblas_sgemm`) is slower on Asahi (host attention
      79.01 vs 64.44 ms) and vectorizing the `pack_kv` K-transpose
      (`pack8_scaled`) leaves QK unchanged (6.03 ms) with identical
      strict maxima.
- [x] Qualify all four register attention blocks. Per-channel value
      scaling and FP32 unscaling resolved the repeat failure.
- [x] Validate the chained head on Asahi. The corrected 69-task program
      passed the [01:45 diagnostic](docs/chained-head-erange.md).
- [ ] Profile chained heads before considering automatic selection.
      Keep the single-tile default and diagnostic guard in place.
- [x] Transfer portable Asahi host lessons to macOS `blocks` (done
      2026-12-30): `convolve` duplicate-window dedup, NEON `Norm`
      final loop, and NEON position add are now shared ARM64 code
      in `src/whisper_native.cpp`. `--blocks --strict` passes with
      maxima unchanged (JFK 0.3839%, extra clips 0.4098%); dedup
      truncates conv1 3000 → 1105 rows and conv2 1500 → 554 rows.
      Encode 28.03 → 27.79 ms / body 23.06 → 22.97 ms in the first
      paired run; wall gain is decode/outside-encode CPU variance
      (repeat run 199.08/41.18 ms under load, same maxima). Channel-
      major FFN, cross-KV and decoder/mel/sampling stay Linux-only.
- [ ] Reprofile `blocks`; reduce intermediate transfers, host GELU,
      normalization, and per-program overhead. Profile now collected
      (see above); reduction still open. Apple attention segments
      (9.59 ms) dominate body, then host FFN blocks 0-1 projections
      and GELU (6.63 + 2.34 ms).
- [ ] Pursue fewer intermediate materializations / accurate fusion
      across adjacent stages, preserving FP32-sensitive bias/residual
      placement. Unblocked: the macOS `blocks` profile is collected;
      fusion experiments still need `--strict` + 5% gates.
- [ ] Validate on additional independent real speech (not just JFK /
      synthetic clips). Blocked on the 7-clip strict gate setup.
- [ ] Gate: `scripts/ci_fused.py --strict` (0.5% NRMSE,
      histories/argmaxes/transcripts) with both encoder and wall medians
      within 5% of the contemporaneous fastest fused reference before
      changing any default.
