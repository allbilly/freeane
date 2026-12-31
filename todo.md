# Asahi M1 work remaining

**Priority: establish register semantics.** Preserve the fast Whisper
configuration as a regression baseline. Expanded speech coverage is a
separate accuracy goal. [Completed work and measurements](docs/results/asahi-reg-631fbbd.md)
live in the results log.

**Hardware safety:** recovery and the [row-zero comparison](docs/results/asahi-reg-631fbbd.md#row-zero-hardware-comparison)
passed after the H=8 add returned 30 bad outputs. Do not retry that submission or the earlier PadTop fault.
Keep H=8 and both padding fields offline. Follow [AGENTS.md](AGENTS.md)
and [ANE recovery](docs/ane-recovery.md) before any future hardware work.
A passing baseline alone does not resolve the H=8 discrepancy.

## Self-programmable on Asahi (no macOS needed)

Descriptor generation and guarded hardware probing are done here, not
on macOS: `scripts/asahi_channel.py`, `scripts/h13_common_decode.py`,
`scripts/h13g_regs.py`, and `scripts/asahi_channel_probe.py` build H13
descriptors directly (H=2/H=4, step 288/304, patch `0x26`/`0x36`,
flags 0/4/8/64/128). Every submit is Python-validated first,
baseline-gated (`0 bad of 18432`), single ioctl, stop on first fault,
and a wedged device is recoverable by unbind/bind
(`docs/ane-recovery.md`). `~/ANEForge/aneforge/build.py` refuses
non-darwin, so genuine ANECCompile exports are the only macOS-only
part; `~/ane` and `~/allbilly_ane-hwx-parser-updates` are HWX
parsers/examples, not descriptor generators.

## Python-first verification

Verify every ANE submission in Python first (printable descriptor,
host oracle, single guarded dump) before any C++ hardware run —
see AGENTS.md rule 0. `scripts/kdm_conv_probe.py` already verifies
KDM kernel/repack/pack/unpack for conv1 geometry (single and
multi-chunk); C++ conv1 failures traced to mel input in manual
invocations missing the `ci_fused` env, not the KDM path.

## Register research — hardware evidence required (self-programmable)

Self-programmed plan for all four open items:
[docs/register-self-program-plan.md](docs/register-self-program-plan.md).
All self-programmed variants are done (2026-12-31). What remains is
only compiler provenance (macOS) and independent captures for the
fatal layouts. Unverified fields stay candidate-only; unwritten bits
zero. No public reference documents H13 (`ZinAneTd<7u>`) bit-level
semantics — local hardware evidence only.

### Done on hardware (2026-12-31, baseline-gated, single ioctl)

- **Patch/tile:** tile advance TH=1/2/3, overlaps 0/1/2, patches
  `0x16`/`0x26`/`0x36`, H=2/H=4, steps 288/304 and signed -288.
  Patch `0x09` H=2 TH=1: `0 bad of 288`. Patch `0x44` (Pw=16) writes
  only even patches at H=2 (128 bad of 288), H=4 (256 bad of 576),
  H=6 W=64 (192 bad of 384), stride/tile independent. H2A 64-byte
  granule model hardware-proven by P2.1 `0x15` `0 bad`, P2.2 `0x14`
  `128 bad` (identical to `0x44`), P2.3 `0x45` `0 bad`; masked
  oracle 0 mismatches on all six dumps.
- **Broadcast:** bits 1 and 5 (H), bit 4 (first-source W), bits
  2/6/7 channel-mode oracle-consistent; bit 3 is a freeze (Src1
  frozen for planes >0), not a broadcast.
- **Patch limit:** P3.1 H=6 W=144 TH=3 and TH=6, both `0x26` and
  `0x36`: all `0 bad of 864` row-major. H3A (TH<=Ph cap) and H3B
  (patch-major L2) rejected; H3C (compiler choice) consistent.
- **Cross-swaps:** signed -288 TH=2/TH=3 and step 304 H=2, all
  `0 bad`; generated `0x4824` pairs hardware-proven.
- **Transpose masks:** bit 9 flag 512: 8-wide fetch mask per
  32-element granule at H=2 and H=4 (48 identity, 96 zero per row,
  no y-shift). Bit 10 flag 1024: fixed 32-slot write window,
  only `x=0` fetched (source `x=32`) at H=2 and H=4.

### Banned — do not retry

- Bit 0 (H=2/H=4), flag 256 (bit 8, H=2 unique-ID: `err=-110`,
  recovered by unbind/bind), patch `0x02`, transposed DMA-plane
  descriptors (aligned/unaligned, Src1/Src2, H=2/H=4), PadTop
  (ENOSPC), PadBottom=1 (`err=-110`), H=8 add. Patch-matched DMA
  rejected (556 bad of 576).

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

**Compiler-provenance state (local macOS runs, all decoded):**
Steps 5–8 live on `~/Apple-Neural-Engine` `ci/h13-batch`
(unpushed — the user must push; agent push fails: no GitHub
credentials in this session) and are wired into `h13-compiler.yml`.
The recorded `b615e47` Step 5 commit never existed; its replacement
is `silicon/h13_step5.py` (17 MIL cases: matmul transpose combos,
exp width sweep, fused transpose+add). Hosted run `52938944825`
completed **failure** (macos-15/26 compile jobs cancelled, drift
failed); local macOS runs replace waiting on that queue.
Step 5 (17/17): matmul transposes emit `0x0030 = 0`, exp sweep
`0x002c = 0` — [docs/results/h13-step5-macos.md](docs/results/h13-step5-macos.md).
Step 6 (14/14): PE-heavy two-source MIL emits `0x002c` (incl.
`0x26`) and `0x0030 = 0x10`, no transpose bits, no `0x36`, no
stride-288 pair, no nonzero pads —
[docs/results/h13-step6-macos.md](docs/results/h13-step6-macos.md).
Step 7 (17/17): `transpose` MIL, `transpose`+`add` sweeps, and
width-144 `add` pairs capture the stride-288 compiler pair (full
second source 288 bytes vs broadcast 16 bytes); transpose bits,
`0x36`, and nonzero pads did not emit in those cases —
[docs/results/h13-step7-macos.md](docs/results/h13-step7-macos.md).
Step 8 (20/20): channel-axis `reduce_mean`/`reduce_sum`,
`softmax` fused with channel reduces, `mul(x, x)` sweeps, and
pad-free `conv` capture transpose bits **8 and 10** (`0x501` from
`softmax`+reduce, `0x400` from channel reduces for all C >= 2);
bit 9, `0x36`, and nonzero pads still never emit — ANECCompile
rejects any nonzero `conv` pad on `h13` and `h13g`, so pad
evidence cannot come from HWX exports —
[docs/results/h13-step8-macos.md](docs/results/h13-step8-macos.md).
The four open items above stay open — compiler captures only,
candidate-only pending Asahi proof.

**Truly needs macOS (only):** genuine ANECCompile exports / compiler
provenance. Everything else above is self-programmable on Asahi with
Python-first, baseline-gated, single-ioctl guarded probes.

Apply the [validation ladder](docs/h13g-linear.md) before production use:
decode CI, exact baseline, isolated mutations, zero-mel, JFK `--strict`
and seven-clip `--strict`. Stop at the first fault.

## Whisper — expanded accuracy coverage

Completed 2026-12-31 (qualified-by-split); see [docs/results/asahi-reg-631fbbd.md](docs/results/asahi-reg-631fbbd.md#completed-whisper-expanded-accuracy-coverage).

## Deferred

Resume [speculative decoding](docs/m1-speculation.md) only when a suitable
draft/target pair is available.
