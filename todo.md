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

Status update 2026-12-31 (recorded on `ci/macos-hosted`, not yet merged
here): the self-programmed hardware variants below were executed
baseline-gated on Asahi and recorded in
`docs/results/asahi-reg-631fbbd.md` on that branch — patch/tile,
broadcast, patch-limit (P3.1: `0x26` and `0x36` both `0 bad of 864`),
cross-swaps, and transpose masks (bit 9 fetch mask, bit 10 write
window). Compiler provenance Steps 5–8 (`docs/results/h13-step{5,6,7,8}-macos.md`
on `ci/macos-hosted`) capture transpose bits 8/10 and the stride-288
pair locally; bit 9, `0x36`, and nonzero pads never emit. The
checklist below stays open here until the `ci/macos-hosted` evidence
is merged; all fields remain candidate-only pending Asahi proof.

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
      on the exact-dot chain program. Done on `ci/macos-hosted`
      2026-12-31 (unmerged): TH=1/2/3, patches `0x16`/`0x26`/`0x36`,
      `0x44` even/odd rule, P2.1–P2.3 granule proof — see
      `docs/results/asahi-reg-631fbbd.md` there. Pads remain
      decode-only (fatal on silicon; ANECCompile rejects nonzero
      `conv` pads).
- [ ] `0x0030` bits `[10:0]` on dumped Whisper QKV/FFN register
      programs (two-source PE). Done on `ci/macos-hosted`
      2026-12-31 (unmerged): hardware masks for bits 9/10, compiler
      captures of bits 8 (`0x501`) and 10 (`0x400`) in Step 8;
      bit 9 never emits. Candidate-only pending proof.
- [ ] L2 `0x4824` signed stride on the chain program. Done on
      `ci/macos-hosted` 2026-12-31 (unmerged): signed -288 and
      step 304 cross-swaps all `0 bad` — see
      `docs/results/asahi-reg-631fbbd.md` there.
- [ ] Stride-288 H=2/H=4 cross-swap (A/B compiler, C/D forced) after
      extending `h13g::linear` with patch-exponent/L2-stride overrides.
      Encoder extension done (`LinearOverrides`: Common `0x002c` on
      input/output, L2 `0x4824` on output; default bytes unchanged,
      `h13g-linear-bytes` passes). Hardware done on `ci/macos-hosted`
      2026-12-31; genuine ANECCompile pair captured locally in
      Step 7 — hosted validation pending push.
- [ ] `0x002c` patch-cap test: `0x26` (256) vs `0x36` (512) on
      dual-source PE — hard silicon limit or compiler heuristic?
      Done on `ci/macos-hosted` 2026-12-31 (unmerged): P3.1 both
      patches `0 bad of 864` (compiler choice, not a silicon cap);
      compiler never emits `0x36` (Steps 5–8).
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

