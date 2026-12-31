# Briefing for external advice: Apple ANE (M1/H13) register semantics

## Goal

Reverse-engineer Apple Neural Engine (ANE) H13 register semantics on an
Asahi Linux M1 (T8103, kernel 7.3.8+, FreeANE driver 8213e57) by building
synthetic, guarded, single-task descriptors, submitting them to
`/dev/accel/accel0`, and comparing raw dumps against exact FP16 host
oracles. Priority is register semantics, not speed. Preserve the fast
Whisper baseline (80/80 JFK vectors, 29.91 ms encode, 81.27 ms wall)
as a regression baseline. Do not promote unverified register fields from
offline decoding alone; keep them candidate-only.

## Safety constraints (hard)

- Before every hardware experiment: baseline gate
  `FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit` must return
  exactly `output: 0 bad of 18432`.
- No hardware submissions while wedged; decode-only probes only.
- Stop on the first fault; never retry a failed submission.
- Do not retry: the H=8 add (30 bad outputs), the earlier PadTop fault,
  bit 0 (wedged at H=2 and H=4), or the patch `0x02` descriptor.
- Recovery without reboot: platform unbind/bind reclaims wedge-preserved
  mappings and restores baseline health (proven repeatedly).
- `sudo -n true` requires a password on this machine.

## What is already proven (hardware, with guards intact)

- `0x4824` (Src2 row stride) is signed: H=2, step −288 returned
  `0 bad of 288`; signed row-1 address 672 is inside the 1,344-byte
  region, unsigned reading (2,097,824) is far outside.
- `0x0030` bit 1 = Src1 H broadcast, bit 5 = Src2 H broadcast
  (row-zero repeats, exact FP16).
- `0x0030` bit 4 = Src1 W broadcast (H=4 dump, `0 bad of 576` against
  the corrected oracle). Note: this contradicts the candidate nibble
  assignment in `h13_common_decode.py` (Src1 bits 0–3, Src2 bits 4–7
  with axes W,H,D,C); flag 1 is the second source's W broadcast, but
  flag 1 wedges in this layout.
- H13 `0x0028` is TileHeight only (bits 16–31 pad); TileOverlap/pad
  fields are H16+. TileHeight 2 / Overlap 1 returned control output
  (`0 bad of 576`) — scheduling-only or different semantics.
- Patch `0x02` (4×1) wrote only the first 4 elements per output row and
  changed the tail guard: the output L2 plane is laid out patch-by-patch
  with a stride 4 elements short of a full row, so a row-major DMA
  output plane cannot match it.

## Current problem 1: D/C broadcast layout (bits 2, 3, 6, 7) — NEW evidence

At size-1 D/C axes, flags 4/8/64/128 all returned `0 bad of 288` (no-op,
not discriminating). A two-channel / two-depth layout was built offline
(`scripts/asahi_channel.py`, `scripts/asahi_channel_probe.py`):
Din/Dout (Common `0x0004`/`0x0018`) = 2 for depth, Cin/Cout
(`0x000c`/`0x0010`) = 2 for channel; L2 channel stride = whole H×W
plane (PITCH·H), row stride = PITCH / second_step, plane and depth
strides = whole plane; TileDMA plane/depth strides = DMA·H; L2
regions sized as in the single-plane layout (Src1 base 0, Src2 base
304·H+64, result base 2× that). Offline tests pass 5/5 and predict
plane-1 broadcast differences.

Hardware run, channel mode, H=2, step 288, patch `0x26`, flag 8
(bit 3, Src1 C broadcast), baseline `0 bad of 18432`: completed, no
wedge, but **288 bad of 576** (plane 0 exact, plane 1 wrong in every
element). Dump analysis:

- Plane 1, x=0–63: value = Src1(plane 0, row 1, x=0) + Src2(plane 0,
  row 1, x) — i.e. both sources read L2 offset 288 (row 1 of plane 0),
  not plane 1.
- Plane 1, x≥64: no (plane, row, x-mode) fit in the tight L2 layout.
- Plane 1, row 1: fits are ambiguous, e.g. Src1(plane 0, row 1, x=0)
  + Src2(plane 1, row 0, x), or Src1(plane 1, row 1, x=0) +
  Src2(plane 0, row 0, x).

Suspected causes (unresolved): (a) the L2 regions are sized for one
plane, so plane 1 overlaps Src2's region; (b) the register order for
channel/row/plane/depth strides in the L2 block (0x480c/0x4810/
0x4814/0x4818 for Src1, 0x4820/0x4824/0x4828/0x482c for Src2) is
misassigned, e.g. channel stride may actually be 0x4814/0x4828 and
the flat L2 address may be base + (plane·H + row)·row_stride;
(c) the PE address formula may ignore the channel stride and use
row stride for both plane and row steps.

Question: How should a C=2 (or D=2) two-source elementwise add be
encoded on H13 — which registers are channel/row/plane/depth strides
for each source, how are L2 bases/regions sized for multiple planes,
and what should TileDMA plane/depth strides be? What exact descriptor
values would make plane 1 read plane 1 for both sources?

## Current problem 2: Transpose bits 8/9 (and C-to-W bit 10)

Flag 256 (bit 8) timed out (err=-110); flag 512 (bit 9) completed with
285 bad of 288. Four transposed-descriptor attempts (W-row DMA plane,
H·2/2 L2 strides in both assignments) wedged; all recovered by
unbind/bind. The H13 structs confirm 0x480c/0x4820 = ChannelStride and
0x4810/0x4824 = RowStride, so the wedge is in the DMA→L2 plane layout
for transposed sources, not the stride assignment alone. No H13
transpose example exists in online sources (freedomtan/coreml_to_ane_hwx
H13/H16/H17 register maps, DeepWiki).

Question: What is the correct DMA→L2 layout for a transposed source
plane on H13 (DMA row stride, plane/depth strides, L2 channel/row
strides, and how the transposed plane is packed)? Why would both
stride assignments wedge?

## Current problem 3: Patch geometry and the 0x26 vs 0x36 limit

Patch exponents affect output plane layout, not scheduling only.
`0x26` (width exp 6, height exp 2) and `0x36` (width exp 6, height
exp 3) both produce exact output at H=2/4, so H=2/4 cannot
distinguish a 256 vs 512 element patch limit. A patch-matched output
DMA descriptor cannot be built safely without an independent patch
capture.

Question: What is the output L2 plane layout as a function of patch
width/height exponents, and what DMA plane strides describe it for
a 4×1 patch? How can 0x26 vs 0x36 be distinguished without H=8?

## Current problem 4: Whisper original register schedule

Fast baseline (80/80) is preserved, but the original register
schedule fails seven-clip `--strict`: 5 of 118 failed, max NRMSE
1.2399% (limit 0.5%), encode 29.76 ms. Hybrid fails 4 of 118,
max 0.7371%. `register-late-attn-split` passes 118/118 (max 0.4487%,
encode 62.63 ms) using host attention + split FFN on layers 0–1 and
register attention + split FFN on layers 2–3. This isolates failures
to (a) register attention on early layers and (b) fused RegisterFFN
on late layers, but the root cause within those paths is unknown.

Question: What precision/layout mechanisms in register attention and
fused RegisterFFN would produce ~1% NRMSE errors only on some clips,
and how could they be fixed while keeping the fast path?

## Blocked (needs macOS / independent capture)

- Genuine H=2/H=4 compiler exports with different second-source row
  strides (compiler cross-swaps).
- Independent H13 transpose and patch captures.
- Bits 0, 8, 9, 10 remain candidate-only; do not retry wedged layouts.

## What we need from advice

Concrete, checkable hypotheses with register values and address
formulas — not general explanations. Every hardware proposal must be
baseline-gated, single-submission, guard-checked, and stop-on-first-
fault. Unverified semantics stay candidate-only.
