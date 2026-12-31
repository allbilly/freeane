# Self-programmed plan to finish the open todos

All four open todos in `todo.md` are pursued with self-programmed
descriptors (Python-first, baseline-gated, single-ioctl guarded
probes), not compiler captures. Hardware safety per `AGENTS.md`:
baseline gate `output: 0 bad of 18432` before every submit, stop on
first fault, never retry a failed submit, unbind/bind recovery.

## 1. Patch and tile geometry (`0x002c`, `0x0028`)

Proven: tile advance (TH=1/2/3, overlaps 0/1/2, patches
0x16/0x26/0x36, H=2/H=4, steps 288/304); patch 0x44 writes only
even patches (Pw=16, Ph=16) at H=2 and H=4.

Remaining self-programmed ways:
- Patch 0x09 (Pw=512, Ph=1) H=2/H=4, TH=1/2: extend
  `asahi_elementwise` patch choices; single patch row wider than
  W=144 discriminates patch-major stride models.
- Patch 0x44 with step 304 and TH=2/3: confirm the even/odd rule
  is stride/tile independent.
- Padding via extended `0x0028` high bits: PadBottom=1 first
  (TH=4, H=4) — PadTop=1 faulted ENOSPC, do not retry PadTop.
  Extend `asahi_elementwise` validate to accept pad bits and
  predict shift_top / zero_bottom_tail models offline first.
- Patch-major L2 via patch 0x02: fatal in this descriptor family
  (H=2/H=4, TH=1/2, steps 288/304 all wedge). No more variants;
  needs a different L2 layout (patch-matched DMA rejected).

## 2. Broadcast and transpose (`0x0030[10:0]`)

Proven: bits 1, 5 (H); bit 4 (first-source W); bits 2, 6, 7
channel-mode oracle-consistent; bit 3 freeze model (H=2, H=4,
channel + depth flag 4 discriminates depth).

Remaining self-programmed ways:
- Bits 8/9 (transposes): transposed DMA-plane descriptors wedge
  aligned and unaligned (Src1, Src2, H=4). Try H=2 only with
  aligned L2 stride 16 and step 304 (one attempt each, stop on
  first fault). Channel flag 256/512 with plane stride already
  completed (285 bad of 288) — classify dump offline.
- Bit 10 (C-to-W): flag 1024 completed (288 bad of 288, plane
  rearranged); classify dump offline against out_c_to_w model
  in `h13_broadcast_transpose_probe.py` (selftest PASS).
- Bit 0: wedged at H=2/H=4 — do not retry.

## 3. Two-source patch limit (`0x26` vs `0x36`)

H<=4 cannot distinguish (py never >0); H=6 W=64 dumps byte-identical.
Self-programmed ways:
- H=6 with tile_height 2/3 and patch 0x26 vs 0x36 via
  `h13_patch_h6_probe` (extend if needed): tile boundaries may
  expose py>0 rows differently.
- H=6 patch 0x44 (Pw=16, Ph=16): Ph=16 > H=6, py always 0 but
  patch-major offset discriminates.
- H=8 is offline-only (do not retry). Compiler choice evidence
  comes from the queued Apple-Neural-Engine `h13-compiler` run.

## 4. Compiler cross-swaps (channel stride 288)

Generated pairs hardware-proven (`0x4824` signed proof; selftest
PASS: A->C 144 differing, B->D 432). Self-programmed ways:
- Signed -288 at H=2/H=4 with tile_height 2/3 (extend
  `asahi_add_probe` step -288 + tile): cross-swap + tile interaction.
- Step 304 cross-swap at H=2 (done at H=4 TH=2 ov=1: 0 bad).
- Genuine ANECCompile pair still needs the queued
  Apple-Neural-Engine `h13-compiler` artifact (macos-15/26).

## Status (2026-12-31) — all self-programming tasks done

Executed and recorded in `docs/results/asahi-reg-631fbbd.md`:
- Patch 0x09 H=2 TH=1: `0 bad of 288`. Patch 0x44 step 304 H=4:
  same 256 bad (even/odd rule stride-independent). Patch 0x44
  even/odd rule confirmed at H=2 (128 bad of 288), H=4 (256 bad
  of 576), and H=6 W=64 (192 bad of 384): odd patches zero,
  even patches oracle-exact.
- PadBottom=1: wedged (`err=-110`); padding stays decode-only.
- H=2 aligned transposed step 304, Src1 and Src2: both wedged.
  Transposed DMA-plane descriptors are fatal in every layout tried.
- H=6 tile patch-limit TH=2 and TH=3: `0 bad of 384` both patches,
  dumps byte-identical — tile does not distinguish 0x26/0x36.
- Cross-swap + tile: signed -288 TH=2/TH=3 and step 304 H=2:
  all `0 bad`.
- Depth flag 4 at H=2: 288 bad of 576 (Src1 D ≠ expected in
  depth mode; contrast channel mode: 0 bad).
- Patch 0x02 fatal in this descriptor family (H=2/H=4, TH=1/2,
  steps 288/304 all wedge); patch-matched DMA rejected.

Remaining: the hosted `h13-compiler` run `52938944825` completed
failure (compile jobs cancelled). Local macOS Steps 5–8
(`~/Apple-Neural-Engine` `ci/h13-batch`, unpushed) compiled
17/17, 14/14, 17/17 and 20/20 cases and decoded every HWX — see
`docs/results/h13-step{5,6,7,8}-macos.md`. Step 8 captures
transpose bits 8 (`0x501`) and 10 (`0x400`); bit 9, `0x36`, and
nonzero pads never emit (ANECCompile rejects any nonzero `conv`
pad on `h13`/`h13g`). The 4 todos stay open pending hosted
artifact decode-validation and Asahi hardware proof. No further
self-programmed variants are planned.
