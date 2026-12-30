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

## Speculative decoding (deferred)

Deferred: no small-LLM speculative decoder exists in the current
work; do not pursue prompt-set width selection or learned-draft
evaluation until a suitable draft/target pair is available. See
`docs/m1-speculation.md`.

## Prerequisites

- [ ] Authorized Asahi M1 Linux access (dual-boot or remote runner)
      plus a privileged recovery path; record kernel and FreeANE commit.
      Access present (`/dev/accel/accel0`, `apple,t8103-ane`). A wedge is
      recovered by platform unbind/bind (proven 2026-12-30, no reboot);
      `modprobe -r` fails on refcount 1, and installing a new `.ko` still
      needs a reboot. Unbind/bind and new-module installs need sudo, which
      requires a password on this machine.

## Register naming / hardware proof (mutation, not disassembly)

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

- [ ] Profile chained heads before considering automatic selection.
      Keep the single-tile default and diagnostic guard in place.
- [ ] Reprofile `blocks`; reduce intermediate transfers, host GELU,
      normalization, and per-program overhead. Latest capture
      `docs/results/whisper-macos-tiny-blocks-windowneon.csv`
      (encode 27.49, body 22.52, projections 5.78, GELU 1.87,
      LayerNorm 1.33 ms) after exact-cap window plans and NEON
      residuals. GELU is already NEON (`whisper_gelu`) and LayerNorm
      already uses vDSP moments + NEON final loop, so no further
      safe host win was found; remaining per-program overhead is
      inside Apple-compiled segments (opaque). Apple attention
      segments (9.51 ms) dominate body, then host FFN blocks 0-1
      projections and GELU (5.78 + 1.87 ms).
- [ ] Pursue fewer intermediate materializations / accurate fusion
      across adjacent stages, preserving FP32-sensitive bias/residual
      placement. Opt-in `blocks-all-ffn` measured 2026-12-30: body
      22.52 → 19.22 ms but `--strict` fails (JFK 0.5285%, repeat
      0.9558%); default stays late-FFN. Next experiment: tanh-form
      GELU in early FFN segments, still opt-in only.
- [ ] Validate on additional independent real speech (not just JFK /
      synthetic clips). Blocked on the 7-clip strict gate setup.
- [ ] Gate: `scripts/ci_fused.py --strict` (0.5% NRMSE,
      histories/argmaxes/transcripts) with both encoder and wall medians
      within 5% of the contemporaneous fastest fused reference before
      changing any default.
