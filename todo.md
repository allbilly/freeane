# Asahi M1 work remaining

**Priority: establish register semantics.** Preserve the fast Whisper
configuration as a regression baseline. Expanded speech coverage is a
separate accuracy goal. [Completed work and measurements](docs/results/asahi-reg-631fbbd.md)
live in the results log; finished register items are archived in
[docs/results/register-completed-2026-12-31.md](docs/results/register-completed-2026-12-31.md).

**Hardware safety:** recovery and the [row-zero comparison](docs/results/asahi-reg-631fbbd.md#row-zero-hardware-comparison)
passed after the H=8 add returned 30 bad outputs. Do not retry that submission or the earlier PadTop fault.
Keep H=8 and both padding fields offline. Follow [AGENTS.md](AGENTS.md)
and [ANE recovery](docs/ane-recovery.md) before any future hardware work.
A passing baseline alone does not resolve the H=8 discrepancy.

## Open — compiler provenance done locally (Steps 5–8); remaining is hosted validation + Asahi hardware proof

- [ ] **Patch and tile geometry (`0x002c`, `0x0028`) — padding only.**
  Patch-major L2 is rejected on hardware (H=6 W=144, row-major
  `0 bad of 864`). Padding fields stay decode-only (both fatal on
  silicon); ANECCompile rejects any nonzero `conv` pad on `h13`
  and `h13g`, so no HWX-export pad capture exists — pads remain
  candidate-only pending Asahi proof.
- [ ] **Broadcast and transpose (`0x0030[10:0]`).** Bits 8 and 10
  are compiler-captured (Step 8: `0x501` from `softmax`+channel
  reduce, `0x400` from channel reduces for all C >= 2); bit 9
  never emits in any fused form tried. All three stay
  candidate-only pending Asahi hardware proof.
- [ ] **Two-source patch limit (`0x26` vs `0x36`).** Hardware cap
  disproven (P3.1: both patches `0 bad`). The compiler never
  emits `0x36` in the Step 5–8 sweeps (hi saturates at 2 for
  lo 6); `0x36` is hardware-only evidence, candidate-only.
- [ ] **Compiler cross-swaps (channel stride 288).** A genuine
  ANECCompile pair is captured locally (Step 7: width 144, full
  second source 288 bytes vs broadcast 16 bytes). Pending:
  hosted `h13-compiler` artifact decode-validation after push,
  and Asahi hardware proof.

**Truly needs macOS (only):** genuine ANECCompile exports / compiler
provenance. Everything else is self-programmable on Asahi with
Python-first, baseline-gated, single-ioctl guarded probes.

Apply the [validation ladder](docs/h13g-linear.md) before production use:
decode CI, exact baseline, isolated mutations, zero-mel, JFK `--strict`
and seven-clip `--strict`. Stop at the first fault.

## Deferred

Resume [speculative decoding](docs/m1-speculation.md) only when a suitable
draft/target pair is available.
