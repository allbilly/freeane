# Briefing for external advice: Apple ANE (M1/H13) register semantics

Updated 2026-12-31. Goal: reverse-engineer H13 register semantics on an
Asahi Linux M1 (T8103, kernel 7.3.8+, FreeANE driver 8213e57) with
self-programmed, guarded, single-task descriptors vs exact FP16 host
oracles. Priority is register semantics, not speed. Fast Whisper
baseline preserved (80/80 JFK, 29.91 ms encode, 81.27 ms wall);
expanded accuracy is qualified-by-split (`projections`/`split`/
`last-split`, all 118 seven-clip vectors). Unverified fields stay
candidate-only.

## Safety constraints (hard)

- Baseline gate before every hardware experiment:
  `FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit` →
  exactly `output: 0 bad of 18432`.
- Python-first: printable descriptor, host oracle, single guarded
  dump before any C++ hardware run.
- No submissions while wedged; stop on first fault; never retry a
  failed submit.
- Do not retry: H=8 add, PadTop fault, bit 0, patch `0x02` (fatal
  in this descriptor family: H=2/H=4, TH=1/2, steps 288/304),
  transposed DMA-plane descriptors (aligned and unaligned, Src1/Src2,
  H=2/H=4, steps 288/304), PadBottom=1 (wedged).
- Recovery without reboot: platform unbind/bind (sudo-free after
  `chmod 0666` on bind/unbind; sudo password `asahi` if needed).

## Proven (hardware, guards intact)

- `0x4824` (Src2 row stride) is signed: H=2, step −288 → `0 bad of 288`.
- `0x0030` bit 1 = Src1 H broadcast, bit 5 = Src2 H broadcast.
  Bit 4 = Src1 W broadcast (H=4, `0 bad of 576`). Flag 1 is the
  second source's W broadcast (contradicts the candidate nibble
  assignment in `h13_common_decode.py`).
- Bits 2, 6, 7: channel-mode oracle-consistent at H=2 and H=4
  (flags 4, 64, 128: `0 bad of 1152`/`0 bad of 576`).
- Bit 3 (Src1 C) is a **freeze** model, not plain broadcast:
  H=2 and H=4, channel mode — plane 0 exact, plane 1 all wrong;
  offline decomposition: Src1 frozen at value 36 (L2 offset 296)
  for all rows, Src2 at `(plane+y)*288 + 2x`. Depth flag 4 at
  H=2 gives 288 bad of 576 (Src1 D ≠ expected in depth mode).
- Tile advance: every tile writes its rows — TH=1/2/3, overlaps
  0/1/2, patches 0x16/0x26/0x36, H=2/H=4, steps 288/304, all
  `0 bad`. H13 `0x0028` low bits are TileHeight (functional);
  bits 16–31 pad are H16+ candidates (decode-only; PadTop faulted,
  PadBottom wedged).
- Patch `0x44` (Pw=16, Ph=16): hardware writes only **even** patches
  (odd px=1,3,5,7 zero) at H=2 (128 bad of 288) and H=4
  (256 bad of 576); stride-independent (step 304 same).
- Patch `0x09` (Pw=512, Ph=1) H=2 TH=1: `0 bad of 288`.
- Compiler cross-swaps generated pairs: `0x4824` signed proof;
  selftest PASS (A→C 144 differing, B→D 432).

## Open problems (candidate-only)

1. **Bits 8/9/10 (transposes).** Transposed DMA-plane descriptors
   wedge (err=-110) in every layout tried (W-row DMA plane,
   H·2/2 and aligned 16/2 L2 strides, Src1/Src2, H=2/H=4,
   steps 288/304). Channel flags 256/512 completed (256 timed
   out once, 512: 285 bad of 288). Question: what is the correct
   DMA→L2 layout for a transposed source plane on H13?
2. **Patch-major L2 / padding.** Patch `0x02` writes only the
   first 4 elements per DMA row (L2 stride 140 elements); patch-
   matched DMA rejected (556 bad of 576). Patch `0x44` writes
   even patches only. Question: what is the output L2 plane layout
   as a function of patch width/height exponents, and why are odd
   patches zero?
3. **Patch limit `0x26` vs `0x36`.** H≤4 cannot distinguish (py
   never >0); H=6 W=64 dumps byte-identical; H=8 offline-only.
   Question: hardware limit or compiler choice?
4. **Compiler provenance.** Genuine ANECCompile export pair
   (H=2/H=4, different second-source row strides) is queued in
   `~/Apple-Neural-Engine` `h13-compiler.yml` (macos-15/26, still
   queued since 09:22 UTC). Generated descriptors do not prove
   compiler provenance.

## What we need from advice

Concrete, checkable hypotheses with register values and address
formulas — not general explanations. Every hardware proposal must
be baseline-gated, single-submission, guard-checked, and
stop-on-first-fault. Unverified semantics stay candidate-only.
