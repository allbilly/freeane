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

## Open — compiler provenance only (macOS)

- [ ] **Patch and tile geometry (`0x002c`, `0x0028`) — padding and
  patch-major L2 only.** Padding fields stay decode-only (both
  fatal on silicon); patch-major L2 is rejected at H=6 W=144
  (row-major `0 bad of 864`). Needs an independent capture from a
  working layout via the `h13-compiler` export.
- [ ] **Broadcast and transpose (`0x0030[10:0]`).** Bits 8, 9, 10
  remain candidate-only. Bit 8 wedges in the standard-DMA layout;
  bits 9/10 show fetch/write masks, not transposes. Needs the
  `h13-compiler` transpose batch (standalone `transpose` + fused
  `add(transpose(...), b)`) to get the DMA->L2 layout.
- [ ] **Two-source patch limit (`0x26` vs `0x36`).** Hardware cap
  disproven (P3.1). Only the compiler's patch-byte choice for the
  same geometry remains, from the `h13-compiler` patch sweep.
- [ ] **Compiler cross-swaps (channel stride 288).** Generated
  pairs are hardware-proven; only a *genuine* ANECCompile export
  pair (matching width, different second-source row strides)
  needs macOS. Until then, generated stride-288 descriptors stay
  offline-only synthetic tests for the compiler-pair claim.

**Step 5 state:** The recorded `b615e47` commit never existed. The
replacement is `~/Apple-Neural-Engine` `ci/h13-batch` local commit
`c343dc9` (ahead 1 of `origin/ci/h13-batch` `4387075`, unpushed —
the user must push; agent push fails: no GitHub credentials in this
session). It adds `silicon/h13_step5.py` (17 MIL cases: matmul
transpose combos, exp width sweep, fused transpose+add) and wires
the Step 5 compile step into `h13-compiler.yml`. Hosted run
`52938944825` completed **failure** (macos-15/26 compile jobs
cancelled, drift failed). A local macOS run compiled **17/17** and
decoded every HWX — see
[docs/results/h13-step5-macos.md](docs/results/h13-step5-macos.md).
Result: matmul transposes emit `0x0030 = 0` and the exp sweep emits
`0x002c = 0` everywhere. **Step 6** (`~/Apple-Neural-Engine`
`ci/h13-batch` local commit `95cbe14`, ahead 2, unpushed) adds
PE-heavy two-source MIL (staged softmax/layernorm, explicit
`add(x, y)`, `add` fused with GELU): 14/14 compiled locally and
decoded — see
[docs/results/h13-step6-macos.md](docs/results/h13-step6-macos.md).
PE-heavy graphs emit `0x002c` (including `0x26`) and `0x0030 = 0x10`
(Src2 W broadcast), but no transpose bits, no `0x36`, no stride-288
pair, and no nonzero pads. **Step 7** (`~/Apple-Neural-Engine`
`ci/h13-batch` local commit `85f571e`, ahead 3, unpushed) adds
`transpose` MIL, `transpose`+`add` sweeps, and width-144 `add`
pairs: 17/17 compiled locally and decoded — see
[docs/results/h13-step7-macos.md](docs/results/h13-step7-macos.md).
The stride-288 compiler pair **is** captured (width 144: full
second source 288 bytes vs broadcast 16 bytes); transpose bits,
`0x36`, and nonzero pads still never emit (five `conv` forms
rejected). **Step 8** (`~/Apple-Neural-Engine` `ci/h13-batch`
local commit `c8dd3d8`, ahead 4, unpushed) adds channel-axis
`reduce_mean`/`reduce_sum`, `softmax` fused with channel reduces,
`mul(x, x)` sweeps, and pad-free `conv`: 20/20 compiled locally
and decoded — see
[docs/results/h13-step8-macos.md](docs/results/h13-step8-macos.md).
Transpose bits **8 and 10 are now captured** (`0x501` from
`softmax`+reduce, `0x400` from channel reduces for all C >= 2);
bit 9, `0x36`, and nonzero pads still never emit — ANECCompile
rejects any nonzero `conv` pad on `h13` and `h13g`, so pad
evidence cannot come from HWX exports. The four open items above
stay open — compiler captures only, candidate-only pending Asahi
proof.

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
