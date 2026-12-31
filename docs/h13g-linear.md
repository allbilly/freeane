# T8103 linear commands and tiling

`src/h13g_linear.cpp` generates the Linux and simulator commands for the
four-task schedule. The encoder uses observed mode values
and calculates geometry, DMA strides, coefficient ranges and L2 offsets
from the padded N and K pitches. It uses no template, patch tables or HWX reader.

## Inspecting generated commands

With tests enabled, run these commands on a little-endian host:

```sh
build/test-h13g-linear kernel > build/kernel.bin
build/test-h13g-linear chain 2 > build/chain.bin
python3 scripts/h13g_decode.py build/kernel.bin
python3 scripts/h13g_decode.py build/chain.bin
```

The fixtures use N=K=384. `chain 2` emits a fixed two-pass case. The decoder
walks links, optional DTIDs and packet lengths. It covers the 140 word
addresses written by `h13g_linear.cpp` across Common, KDMA, SrcDMA, L2,
PE, NE and DstDMA. Each result includes the raw word, decoded fields and
the remaining set bits (`unknown`). For offline comparisons, pass an
integer address/value mapping to `registers()` after parsing the container.
`decode()` separates explicit writes (`registers`) from previously written
words omitted by the current descriptor (`inherited`). Their union is the
last observed state. Check enable bits and BAR bindings before using it.
The script is diagnostic only and does not submit commands.

Field references: `allbilly/ane`'s `experimental/m1_register_map.md`,
`experimental/ane_hwx_regs.h` (H13) and `examples/{conv,sigmoid}.py`.
SrcDMA format uses the H13 struct's word 14 (descriptor offset 0x1a4
relative to 0x16c), consistent with the emitted packet. The markdown
address 0x138a4 is outside that packet. KDMA cache hints follow the map;
the H13 struct groups those bits differently.

**Coverage limits.** The 21 fixture addresses have candidate field
layouts (see the audit table below); the span/stride widths are
candidate-decoded (L2 `[20:4]` 17-bit in 16 B units, TileDma
`[31:6]` 26-bit in 64 B units). What remains is unwritten zero bits
(never written in captures), the planner patch-factorization rule, and
hardware semantics/legality. Keep values unchanged until a controlled
experiment establishes their roles. A zero unknown mask only means
the observed set bits fit the map. It cannot validate field semantics.

**Inferred second input.** Offline M1 FP16 `add` exports with two identical
`[1,C,H,W]` operands show the same DMA strides in words 3–6 and 8–11.
For C=64, W=65 and H changing from 1 to 3, row stays 192, plane changes
192 → 576 and both outer strides change 12288 → 36864 bytes. W=129
at H=3 gives 320, 960, 61440, 61440. Compare `ane/examples/elementwise.py`.
In broadcast `sub` with first operand `[1,64,1,65]`, changing the second
operand from `[1,1,1,65]` to `[1,64,1,1]` changes L2 words 8–9 from
144,144 to 16,1024 while words 3–4 stay 144,9216. A scalar gives
16,16. These observations support a second input layout. The span
and stride widths are candidate-decoded (L2 `[20:4]` 17-bit in 16 B
units, TileDma `[31:6]` 26-bit in 64 B units); the exact meaning of
each outer span, secondary control bit and format field is still
candidate only, pending Asahi hardware proof. The decoder marks
these entries `inferred`.

### H13 source audit: remaining nonzero unknown masks

These are masks after subtracting known fields, not whole register values.
The two fixtures above exercise the following 21 addresses:

| Address (hex) | Observed unknown masks (hex) | Evidence and limits |
|---|---|---|
| 0004, 0018 | 1 | Common Din/Dout `[14:0]`. Constant 1 in all 477 Apple-compiler tasks and both FreeANE fixtures (depth 1 for 2D tensors). Candidate decoding; hardware semantics pending Asahi proof. |
| 0008 | 8 | ChCfg bit 3. Identified: set exactly when PE `second_src` is nonzero (66/477 tasks). Input/output format fields are always 2. |
| 0020 | 2041 | Common ConvCfg3d: `kd` `[4:0]`, `sz` `[7:6]`, `pz` `[11:8]`, `oz` `[14:13]`. Constant `0x2041` in all 477 tasks and both fixtures (`kd=1`, `sz=1`, `oz=1`). Candidate decoding; hardware semantics pending Asahi proof. |
| 002c, 0030 | 9, 20 respectively | Words 11/12 (TD `0x154`/`0x158`; `H13Program.cpp` names only `commonPad3 = 0x154`). FreeANE sets `0x002c=9` only on input/output stages (height 32) and `0x0030=0x20` only on the output stage. Candidate decoding (see below, from offline HWX captures and MIL compilation experiments; pending Asahi hardware proof) decodes `0x002c` low byte as `PatchWidth [3:0]` + `PatchHeight [7:4]` and `0x0030` bits `[10:0]` as PE Src1/Src2 broadcast, transpose and output C-to-W flags. Bits `[31:8]` of `0x002c` and `[31:11]` of `0x0030` have no candidate meaning (see mask/shift definitions below); their hardware meaning is unproven pending Asahi proof. A full audit of the 16,058 oracle Common blocks refutes the earlier nibble/channel-flag reading: `0x002c != 0` iff PE PreScale `0x8808 != 0` (1,541/1,541), and `0x0030 != 0` only inside that set (942). `H13Program.cpp` hard-codes `commonPad3 = 4` only in its synthetic `binaryTask`. |
| 0034 | 1, 21, 31 | Common configuration bits 0, 4 and 5. Bits 4–5 are the PreScale/second-source mode: 0 exactly when the `0x8808` upper half is 0 (4,541 tasks); 1 is PE-enabled single-source (212); 2 is PE-disabled with upper present (374); 3 always has a second source (1,384, PE `second_src` 2 or 3). Bit 0 is set in 476/477 tasks. |
| 8808 | 3c000000 | PE PreScale: low half `epsilon` and high half `prescale`, both FP16. The high half matches MIL constants for softmax, GELU and GELU derivative (`0x3c00` 1.0, `0x3000` 0.125, `0x29b9` 0.044708, `0x304b` 0.134155, `0x3800` 0.5). The lower half is 0 in all Apple tasks. Candidate decoding; hardware semantics pending Asahi proof. |
| c800, c804 | 10000, 100000 respectively | KernelCfg bit 16 (`alignment`) and MACCfg `[22:20]` (`arg_output`). Bit 16 is set exactly when KBindings `kernel0=3` with `enabled0=1` (228 tasks; 7 exceptions use coefficient banks 1/6/7). Bit 20 is set in 475/477 tasks and absent only when the MAC word is entirely 0. Candidate decoding; hardware semantics pending Asahi proof. |
| 13840 | 100 | Src1Compressed: `present` bit 0, `comp_info` `[13:8]`, `no_metadata` bit 16. `present` is set in 475/477 tasks, absent only when SrcDMA Format is 0. Candidate decoding; hardware semantics pending Asahi proof. |
| 17800 | 4000000, 4000300 | Destination `cache_hint` `[9:6]` and `fifo` bit 26. Bit 26 is set in 372 tasks, all with `we=1`; the 8 `we=1` exceptions write to L2 scratch. `cache_hint` is 3 in 122 tasks (FreeANE sets 3 only on the input stage). Documented BypassEOW is bit 25. Candidate decoding; hardware semantics pending Asahi proof. |
| 1f800 | 40 | KDMA Pad0: `group_reuse` bit 4, `sparse` bit 5, `lane0_enable` bit 6. Bit 6 is set exactly when KDMA lane 0 is enabled (235/477 tasks). Candidate decoding; hardware semantics pending Asahi proof. |
| 1f8c8–1f8d4, 1f8e8–1f8f4 | 80, 40 respectively | KDMA aligned-kernel enable words (`Bias`, `PostScale`, `Palette`, `Nonlinear`, bit 0) and offset words (`_:6 offset:26`), beyond the documented 16-lane KDMA size array. Constant `0x80` (475 tasks) and `0x40` (469 tasks); words 54–57 are always 0. Candidate decoding; hardware semantics pending Asahi proof. |

**Offline experiment (2026-12-28).** The decoder was run over 62 unique Apple-compiler HWX
`__TEXT` streams (6,511 task descriptors) from `~/ane` and the `mlx-ane-sd`
Asahi cache, plus FreeANE's `kernel` and `chain 2` fixtures, and each unknown address
was correlated with header bindings, InDim/OutDim, Cin/Cout, Conv, PE/NE and DMA
words. Identifications above are correlations, not hardware mutation results.
Hardware mutation was attempted with `chain_probe 2 --submit` on 2026-12-28 but
the unmodified baseline itself failed (`Numerical result out of range`, then
`allocate: No such device`) on kernel `7.3.8+`, and a driver reload needs sudo,
which is unavailable here. The H13 compiler source (`mil-hwx-compiler`) is
template-replay, not a geometry encoder, so `0x002c`/`0x0030` values are baked
into oracle templates. Targeted MIL experiments now confirm the candidate
`0x002c` rule empirically (`lo` from `0x480c`, `hi` capped by task type 3);
it is still pending hardware proof. This 2026-12-28 framing is historical:
unbind/bind recovery and later baseline passes supersede the reload-only
path (see `docs/ane-recovery.md`). Do not mutate those words on hardware
without the baseline gate and a recovery plan.

### Candidate field definitions for Common `0x0028`/`0x002c`/`0x0030` (pending Asahi proof)

These are candidate findings from offline HWX captures and MIL
compilation experiments only. They are not proven hardware
semantics and are not claims about any compiler internals. Each
definition below must be proved by Asahi hardware mutation before
it is treated as fact (see “Asahi hardware proof plan”).

Offset map (from capture layout): TD `0x150` = Common `0x0028`;
TD `0x154` = Common `0x002c`; TD `0x158` = Common `0x0030`.

Candidate decoding:

- Common `0x002c` (TD `0x154`): low byte as two 4-bit raw
  exponents — width `[3:0]`, height `[7:4]` (e.g. `0x44` = 16×16,
  `0x09` = 512×1, `0x35` = 32×8). Bits `[31:8]` have no setter;
  validation reads three 3-bit subfields there — `[11:8]`,
  `[14:12]`, `[16:18]` (required non-decreasing) and `[20:18]` as
  a size exponent — but their writers and exact names are not yet
  established. This is a patch-size word, not a TileOverlap word.
  TileOverlap belongs to Common `0x0028`: TileHeight `[14:0]`,
  TileOverlap `[20:16]`, PadTop `[25:21]`, PadBottom `[30:26]`.
  The stride-mod-128 / `H`-threshold switch observed in fuzzing is
  therefore in the L2 stride choice, not in `0x002c`.
- Common `0x0030` (TD `0x158`): candidate PE broadcast/transpose
  flags. Src1 broadcast `[3:0]` (axis 4 W → bit 0, axis 3 H → bit 1,
  axis 1 D → bit 2, axis 2 C → bit 3); Src2 broadcast `[7:4]`
  (axis 4 W → bit 4 `0x10`, axis 3 H → bit 5 `0x20`, axis 1 D →
  bit 6 `0x40`, axis 2 C → bit 7 `0x80`); Src1 transpose bit 8,
  Src2 transpose bit 9, output C-to-W bit 10. Differential MIL
  fuzzing (2,120 tasks) confirms the low byte at TD `0x158`: W/H/C
  broadcasts give `0x10`/`0x20`/`0x80`, additive (`0x30`, `0x90`,
  `0xA0`, `0xB0`); conv bias finals are always `0x30` (H+W) for all
  Cin/Cout. `0x400` = output C-to-W, `0x200` = Src2 transpose,
  `0x501` = C-to-W | Src1 transpose | Src1 W-broadcast. Bits
  `[31:11]` have no candidate meaning and are 0 in all observed
  captures.
- Common `0x0034` (TD `0x15c`): candidate `Pow2Log2` fields
  `[21:19]`, `[10:8]`, `[13:11]`, `[17:15]`, plus source-routing,
  small-source, task-type and output-transpose flags. These are
  capture correlations only.

The `0x002c` rule is empirically confirmed on targeted MIL probes
(22/22 PE tasks): `lo = clamp(ceil_log2(0x480c / 2), 4, 9)`,
`hi = ceil_log2(H)`, capped to `8 - lo` when `0x34[5:4] == 3`.
It is still pending hardware proof. The L2 stride mod-128 /
`H`-threshold switching is consistent with a bank-conflict cost
sweep (bank width 16, 8 banks, first minimum over
`stride += bank_width * step`, indexed by
`(stride / bank_width) % num_banks`) — a performance optimizer, not
a proven correctness constraint. The patch factorization rule is
extractable from the planner functions; it remains unvalidated
against hardware.

### Mask-and-shift definitions (candidate decoding, pending Asahi proof)

Portable masks/shifts only — no C bitfield ABI assumptions. These
are candidate decoding from offline HWX captures and MIL compilation
experiments only; they are not proven hardware semantics. Bits
outside the candidate fields have no candidate meaning and are
pending Asahi hardware proof. `scripts/h13g_decode.py` decodes these
words the same way, flagging `unknown` only when such a bit is nonzero.

```c
// Common 0x0028 (TD +0x150)
#define H13_COMMON_0028_TILE_HEIGHT_SHIFT        0u
#define H13_COMMON_0028_TILE_HEIGHT_MASK         0x00007FFFu // [14:0]  candidate tile height, pending Asahi proof
#define H13_COMMON_0028_TILE_OVERLAP_SHIFT       16u
#define H13_COMMON_0028_TILE_OVERLAP_MASK        0x001F0000u // [20:16] candidate tile overlap, pending Asahi proof
#define H13_COMMON_0028_PAD_TOP_SHIFT            21u
#define H13_COMMON_0028_PAD_TOP_MASK             0x03E00000u // [25:21] candidate pad top, pending Asahi proof
#define H13_COMMON_0028_PAD_BOTTOM_SHIFT        26u
#define H13_COMMON_0028_PAD_BOTTOM_MASK         0x7C000000u // [30:26] candidate pad bottom, pending Asahi proof
#define H13_COMMON_0028_OTHER_MASK              0x80008000u // [15], [31] no candidate meaning; pending Asahi proof

// Common 0x002c (TD +0x154)
#define H13_COMMON_002C_PATCH_WIDTH_EXP_SHIFT    0u
#define H13_COMMON_002C_PATCH_WIDTH_EXP_MASK     0x0000000Fu // [3:0]   candidate raw width exponent, pending Asahi proof
#define H13_COMMON_002C_PATCH_HEIGHT_EXP_SHIFT   4u
#define H13_COMMON_002C_PATCH_HEIGHT_EXP_MASK    0x000000F0u // [7:4]   candidate raw height exponent, pending Asahi proof
#define H13_COMMON_002C_OTHER_MASK               0xFFFFFF00u // [31:8]  no setter; validation reads [11:8]/[14:12]/[16:18]/[20:18]; pending Asahi proof

// Common 0x0030 (TD +0x158)
#define H13_COMMON_0030_SRC1_BCAST_SHIFT         0u
#define H13_COMMON_0030_SRC1_BCAST_MASK          0x0000000Fu // [3:0]   candidate Src1 broadcast, pending Asahi proof
#define H13_COMMON_0030_SRC1_BCAST_W             (1u << 0)   // 0x001   axis 4 (W)
#define H13_COMMON_0030_SRC1_BCAST_H             (1u << 1)   // 0x002   axis 3 (H)
#define H13_COMMON_0030_SRC1_BCAST_D             (1u << 2)   // 0x004   axis 1 (D)
#define H13_COMMON_0030_SRC1_BCAST_C             (1u << 3)   // 0x008   axis 2 (C)
#define H13_COMMON_0030_SRC2_BCAST_SHIFT         4u
#define H13_COMMON_0030_SRC2_BCAST_MASK          0x000000F0u // [7:4]   candidate Src2 broadcast, pending Asahi proof
#define H13_COMMON_0030_SRC2_BCAST_W             (1u << 4)   // 0x010   axis 4 (W)
#define H13_COMMON_0030_SRC2_BCAST_H             (1u << 5)   // 0x020   axis 3 (H)
#define H13_COMMON_0030_SRC2_BCAST_D             (1u << 6)   // 0x040   axis 1 (D)
#define H13_COMMON_0030_SRC2_BCAST_C             (1u << 7)   // 0x080   axis 2 (C)
#define H13_COMMON_0030_SRC1_TRANSPOSE           (1u << 8)   // 0x100   candidate Src1 transpose, pending Asahi proof
#define H13_COMMON_0030_SRC2_TRANSPOSE           (1u << 9)   // 0x200   candidate Src2 transpose, pending Asahi proof
#define H13_COMMON_0030_OUT_C_TO_W               (1u << 10)  // 0x400   candidate output C-to-W, pending Asahi proof
#define H13_COMMON_0030_OTHER_MASK               0xFFFFF800u // [31:11] no candidate meaning; pending Asahi proof
```

PE coefficient FP16 check: `0x3a62` is exponent 14, mantissa
`0x262` (610), value `(1 + 610/1024) * 2^-1 = 0.7978515625`
(`sqrt(2/pi)`, the GELU tanh prefactor) — not `0.044715` (that is
`0x29b9`).

L2 stride correction: `0x480c` is Src1 **channel** stride and
`0x4810` is Src1 **row** stride (allbilly `m1_register_map.md`).
In the pinned Orion softmax captures, forward task `0x600` emits
`0x002c=0x44` (16×16) and backward task `0x200` emits `0x002c=0x35`
(8×32) with identical `0x480c=64`/`0x4810=768`, tile height and PE
mode. Swapping `0x480c` for `0x4810` therefore cannot fix a
`0x002c` rule — the factorization is planner-chosen. The GELU
`0x400` (`0x44`) vs `0xb00` (`0x09`) split is consistent with, not
proof of, a dual/single-source patch cap: `0x8800[19:18]=2` on
both tasks, and zero L2 Src2 strides do not prove Src2 is unused.

Hardware semantics are still unproven: these are candidate findings
from offline HWX captures and MIL compilation experiments only,
pending Asahi hardware proof. The controlled mutation experiment
(stride 288, H=2 vs H=4, generated A/B and forced cross-swaps C/D,
all other words unchanged, guarded buffers, submission timeout,
known recovery) has not been run. The [T8103 linear probes](results/asahi-reg-631fbbd.md)
used fixed geometry and stopped at a PadTop DART fault. Do not mutate
`0x002c`/`0x0030` on hardware without that plan.

### Asahi hardware proof plan (partially done; remaining proofs open)

Arbitrary registers exist offline only: `h13g::linear`/`h13g::chain`
generate and decode-validate programs, and `chain_probe --submit`
submits single-pass only (multi-pass is decode-only after a T8103
DART fault) with an exact FP16 oracle (weights 0.5, inputs 1.0/1.5,
NaN canary). The 2026-12-28 baseline itself failed on kernel
`7.3.8+` and wedged the ANE; later baseline passes and unbind/bind
recovery supersede that state (see `docs/ane-recovery.md`). No
mutation until a fresh baseline passes.

1. **Prerequisites.** Authorized Asahi access (dual-boot M1 Linux
   or remote M1 Linux runner); record kernel and FreeANE commit.
   Establish recovery first: platform unbind/bind for a wedge,
   reboot fallback, `/dev/accel/accel0` health check. Baseline gate:
   `FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit` must
   pass exactly (`bad=0`). A changed `reg_probe --submit` additionally
   requires `FREEANE_REG_BASELINE_OK=1`.
2. **Mutation harness (done offline).** `reg_probe` generates via
   `h13g::linear`, applies one-word overrides, re-decodes and refuses
   on structural change, uses guarded buffers with canaries and a
   submission timeout/watchdog, and proves the round-trip in CTest.
   The first hardware series stopped at a fault. Input padding is
   decode-only; never repeat the failed submission.
3. **Per-register proofs.** `0x002c` patch exponents and `0x0028`
   TileHeight/Overlap/Pads on the exact-dot chain program;
   `0x0030` bits `[10:0]` on dumped Whisper QKV/FFN register
   programs (two-source PE); `0x4824` on the chain program; the
   stride-288 H=2/H=4 A/B/C/D cross-swap after extending
   `h13g::linear` with patch-exponent/L2-stride overrides.
   Interpret: correct + same latency = redundant; correct +
   different latency = scheduling; incorrect = functional dependency;
   fault = invalid. Guard against out-of-bounds DMA.
4. **Validation ladder.** Decode-only CI → exact baseline → single
   word mutations → Whisper zero-mel smoke → JFK `--strict`
   native vs registers → full 7-clip strict gates. Log kernel,
   commit and dump hashes per run.
5. **Promotion.** Only promote a register from “candidate” to
   “hardware-proven” after step 4 passes; FreeANE hardcodes stay
   until then.

Online cross-checks:

- [allbilly M1 map](https://github.com/allbilly/ane/blob/388a6e689c/experimental/m1_register_map.md),
  [experiments](https://github.com/allbilly/ane/blob/388a6e689c/experimental/expt.md)
  and [compiler differences](https://github.com/allbilly/ane/blob/edefdada/problem.md).
  A tolerated change for one operation does not imply a universal reset value.
- [H13 map](https://github.com/freedomtan/coreml_to_ane_hwx/blob/7e888f0103/hwx_dump/h13_register_map.md)
  and [HWX state carryover guide](https://github.com/freedomtan/coreml_to_ane_hwx/blob/7e888f0103/docs/GUIDE_ANE_HWX_FORMAT.md).
- [H13 descriptor probes](https://github.com/joshuaswarren/mil-hwx-compiler/blob/c19afa3bec/research/h13-td-fields.md)
  corroborate the 16 coefficient base and size ranges through 1f8c4.
- [ANE Guide appendix C.6](https://github.com/sbryngelson/ane-guide/blob/d32b80f4fb/appendices/c-decoded-tables.md)
  lists 4900/4d00/5500 apertures. These differ from c800/13800/1f800
  in the actual T8103 packets; do not transplant offsets between layouts.

## Whisper activation check (offline H13G and M1 macOS)

In the tiny.en first convolution prefixes, enabling GELU changed NE MAC
nonlinear mode from 0 to 2. Each of 16 KDMA buffers grew from 11,584 to
11,712 bytes. Removing the first 128 bytes restored identical coefficient
payloads. The same prefix occurred at all 16 enabled bases of 12 tiny.en
tasks and 25 base.en tasks. Mode 2 alone does not identify the function.

In a separate ANE-only `gelu(EXACT)` sweep of 8,192 FP16 inputs from
-8 to just below 8, outputs at -4 through 4 in steps of 0.25 matched
all 33 little-endian FP16 entries at byte offset 8 of the prefix. Zero
returned -0.0007538795471191406. Linear interpolation with zero/identity
tails differs by up to 0.001099 across the sweep. The remaining bytes,
interpolation arithmetic and tail handling are not fully characterized.
This compares offline exports with live MIL execution; it does not read
the live command buffer or establish that GELU accounts for all logit error.

## First attention head probe

`nonlinear_tables(header, mapping, coefficient_bank, payload)` requires
the original task header and the coefficient segment whose virtual
address equals the supplied BAR value. It skips other bindings and checks
the enabled engines' coefficient ranges. For `u=i/32`, i=0…32, two sets
of 33 FP16 entries match `2**u` and `2/(1+u)` bit for bit. In the fresh
tiny.en/base.en exports, respectively, 72/144 tasks have the first table
on 16 engines and 72/144 tasks have the second on one engine. The 192/400
GELU prefixes above remain unclassified by this formula-only check.

On tiny.en JFK, first block, head 5, final 500 queries, the `t36` prefix
tasks 55–59 matched the full graph's Common, PE and NE writes at tasks
57–61. The value product differed in Common.Config. Other tasks were
rescheduled, so task indices cannot be transferred across graphs blindly.
Using preceding measured FP16 outputs as inputs to FP32 references gave
relative L2 errors of 0.06658% for the first mean, 0.05855% for variance,
0.02172% for scaled scores, 0.05197% for softmax and 0.11461% for the
value product. Each prefix was compiled separately.

An isolated value product reproduced the measured output. Scaling
probabilities by 256 and reversing the scale on the result reduced that
local error to 0.02172%; 4096 overflowed. On the full explicit-erf
graph, scaling all attention tiles by 256 reduced maximum JFK logit
NRMSE from 1.3737% to 1.1005% but raised median encode time from
17.41 to 26.58 ms (five warm samples). Folding a factor of 64 into
value weights and biases and its inverse into output projection weights
gave 1.1806% at 17.40 ms. These experiments miss the 0.5% gate and
are excluded from runtime defaults.

## Whisper register segments

`src/h13g_segments.cpp` generates the fixed-shape commands; the output is
committed as `src/h13g_programs.inc` and verified byte-identical by the
`h13g-segments-cpp` CTest. `src/whisper_h13g.inc` packs each layer's GGML
tensors at startup. The Python scripts (`scripts/h13g_ffn.py`,
`scripts/h13g_head.py`, `scripts/h13g_segments.py`) are retained only as
regeneration reference. Neither the build nor inference reads Apple
command bytes. The reference for
register definitions is `allbilly/ane` (`experimental/m1_register_map.md`
and the H13G examples). The schedule, event masks, DMA format combinations,
L2 mode words, unknown bits and cycle hints are specific to observed H13G
probes. Matching a probe does not resolve their individual bit meanings.

| Program | Tasks | Command bytes | Coefficient bytes |
|---|---:|---:|---:|
| tiny QKV | 4 | 2676 | 886784 |
| base QKV | 4 | 2676 | 1574912 |
| 500-query attention tile | 23 | 15736 | 2176 |
| tiny FFN | 5 | 3444 | 2367488 |
| base FFN | 6 | 4212 | 4205568 |

BAR 0 contains commands padded to the next 16-byte boundary followed by
coefficients. The Asahi driver synthesizes BAR 1 at this aligned offset.
The first 504 bytes are also supplied as the
bootstrap with network ID 0x40. QKV and FFN use scratch 3, input 4 and
output 5. Each starts with a transpose of 1500 dense host rows. QKV
writes separate channel planes of 1504 halves, ordered Q, K, V. FFN
expands in descending slices of 256/1280 or 512/768/768 channels and
contracts in ascending slices of 256 and the remainder. Each engine
receives a 128-byte nonlinear prefix per expansion slice, then groups of
bias and input-major weights. The contraction omits the output bias;
the host adds it after the residual.

The head generator in `src/h13g_segments.cpp` uses BAR 2 for four zero keys, 3 for workspace,
4/5/6 for V/K/Q and 7 for output. The first four tasks prepare dynamic
K and V coefficients. Thirteen score products cover 1504 channels in
reverse order, scaling by 1/8. Five tasks implement max, subtraction
with base conversion, exp2, reciprocal sum and multiplication over 1500
keys. The final dynamic product uses V. The static exp2 and reciprocal
knots are generated mathematically. Each head needs three submissions;
this version copies tiles through the host. The output projection uses
the existing native linear path. V is scaled by 64 and its output
projection weights by 1/64. LayerNorm, residuals, the first two FFN
activations and convolution activations remain on the host.

The default GELU knots fit the piecewise linear interpolant to tanh GELU
by least squares over 65,537 uniformly spaced points on [-4,4]. Knot spacing
is 0.25. No audio or model data enters the fit. The fit is computed in
`src/h13g_segments.cpp` (`fitted_knots`); to use custom knots, pass them to
`ffn_program`/`gelu_table` instead of rebuilding. Only the 66 knot bytes
starting at offset 8 change in each prefix. This differs from the macOS
`blocks` activation; its accuracy results do not transfer.

Offline checks compared all five programs against isolated compiler
probes after BAR relocation. With unscaled layer-zero weights and the
control GELU knots, both QKV and FFN coefficient banks matched exactly
on tiny.en and base.en. The tile tables also matched. With V scaling
and tanh knots enabled, a local mock transport compared the six C++
command/weight buffers against NumPy under ASan/UBSan. Run
`python3 tests/h13g_segments_test.py` for the portable command digests,
DMA range, lane and knot tests (`python3 tests/h13g_segments_test.py` and
the `h13g-segments-cpp` CTest). These checks do not simulate ANE math,
validate the Linux driver or measure speed. Full-encoder single-submission
generation remains open; register field layouts are candidate-decoded
(see above) pending Asahi hardware proof.

Diagnostics are opt-in. `FREEANE_PROFILE=1` is not a CMake option; only
`scripts/build_fused.sh` translates it to `-DFREEANE_WHISPER_PROFILE`
and `-DFREEANE_KDM_PROFILE` to log `WhisperRegister` stage times for QKV,
head tiles, output projection and FFN. Set `FREEANE_H13G_DUMP_DIR` to
dump the exact BAR 0 payload, bootstrap and a manifest once per program
at startup. These files are for offline decoding and debugging only; the
normal path does not read or write them.

## Source comparison

All three compiler checkouts carry the MIT license, copyright 2026 maderix.
No compiler code or data tables were imported. Register names and candidate
bit positions were cross-checked against `allbilly/ane` at `35a4dff`,
`experimental/m1_register_map.md`. Use hardware addresses and packet lengths:
the map's fixed descriptor offsets do not apply to all four tasks.

* [allbilly, 87e8db1](https://github.com/allbilly/mil-hwx-compiler/tree/87e8db1/plugins/H13G/Encoding):
  `H13GTaskEncoder.cpp` provides portable packet serialization, validation,
  task alignment, link construction and decoding. `H13GProgramEncoder.mm`
  still takes controls and register values from target records
  (`H13GTargetData.inc`). The serializer requires a schedule as input.
  `H13GConstantPacker.cpp::packMatrix` consumes an explicit tile list,
  emits bias and weights per engine across 16 engines and pads to 64 bytes.
  This differs from FreeANE's separate weight and bias surfaces.
* [joshuaswarren, 6f46c6a](https://github.com/joshuaswarren/mil-hwx-compiler/tree/6f46c6a/plugins/H13):
  `H13Program.cpp::findH13Register` walks packet ranges; `encodeMatmulParity`
  selects a decoded geometry. `H13LinearTemplates.inc` also describes
  geometry-specific tile groups. `packMatvecWeights` uses a plane
  permutation documented in `research/h13-td-fields.md`. That report's
  typical 504 + 628 byte constant-weight pair differs from this four-task
  stream. `H13ANEC.cpp` checks links and packages surfaces/constants for
  ANEC; FreeANE submits buffers directly. H14's `H14Program.cpp` also looks
  up matvec templates. Neither lookup supplies a base-M1 tile planner.
* [maderix, 077a3e8](https://github.com/maderix/mil-hwx-compiler/tree/077a3e8/plugins/H16G/Encoding):
  only H16G is present. `H16GTaskEncoder.mm` dispatches operations;
  `H16GMatmulEncoder.mm` separates scheduling, single-family encoding and
  tiled emission, including word-indexed stride updates. Its tile decisions
  and descriptor indices have no established T8103 equivalence.

## Host tiling

`freeane_prepare` divides positive N and K into reduction chunks of up to
4,096 terms and output stripes of up to 16,384 columns, capped (in multiples
of 32) so each tile's padded FP16 weight buffer stays at or below 64 MiB
(e.g., 8,192 columns at K=4,096; see [matched timings](m1-weight-timing.md#matched-boundary-timing)). For each tile
it rounds the pitches up to multiples of 32 (starting at 32),
transposes the corresponding FP16 weight rectangle into `[K,N]` with
zero padding and calculates a scaling bound. The source stride remains
the full logical K. Each tile owns a weight buffer, one command
generated by `h13g::linear(N,K)`, and a cached 504-byte bootstrap header
with NID 0x40.

Normally `freeane_run` writes the first K chunk of each stripe directly into the
output, then adds subsequent partials in FP32 after reversing their
individual power-of-two scales. This can differ from a single FP32 dot
product because each partial passes through FP16. For extreme FP32 inputs
with multiple partials, the host uses [wider temporary sums](m1-boundaries.md#precision-sweep)
until the stripe is complete. The output stride
remains the full logical N. The normal submission count is
`ceil(M/32) * ceil(N/16384) * ceil(K/4096)`. Each tile selected for an
[accumulator safety split](m1-boundaries.md) adds `ceil(M/32)` submissions.

`run_tile` batches M in
32s, copies the cached 504-byte bootstrap header, writes active rows to
input, and binds command/unused/constants/scratch/input/
weights/bias/output at indices 0–7. On Linux hardware, batched calls
(`rows > 1`) read uncached DMA output buffers in parallel and lazily
double-buffer output BOs for `m > 32` to overlap host readout with the
next submission. The bootstrap and ioctl are outside
the command comparison. `simulation.cpp` checks pitch and weight strides
independently and regenerates the stream for a full consistency check.

`h13g::chain(n, k, passes)` repeats one encoded program as a linked chain,
rebases each later program's links, renumbers task IDs sequentially (`4p+s`)
and points each pass's matrix dependency at its own input task. No runtime
path submits more than one pass today; the simulator and
`chain_probe 16` exercise chained encodings up to sixteen
passes (see [development simulations](simulation.md)). A 2-pass hardware
trial of the earlier, un-renumbered encoding wedged the ANE after a DART
fault; it has not been retried.

## Reconstructed schedule at N=K=768

| Byte start | Bytes | Header words | Observed data flow |
|---|---:|---:|---|
| 0x000 | 504 | 10 | input 4 to scratch 3, four 12,288-byte slices |
| 0x200 | 632 | 11 | weights 5, coefficient DMA from 3, DTID 0 |
| 0x500 | 504 | 10 | bias 6 to L2 base 0 |
| 0x700 | 504 | 10 | L2 to output 7, end of network |

Packet headers encode `(count-1)<<26 | address`. The matrix task sets
TDE, adds a dependency word, and writes 62 consecutive coefficient words.
The other tasks write 18 and 12 words in disjoint ranges. Each link uses
the next unpadded word count minus one and a 256-byte-aligned byte offset.
The final 8 padding bytes bring the submission to 0x900 bytes.

At this pitch the row is 1,536 bytes, the surface is 49,152 bytes and
the L2 workspace starts at `2*N*(32+1)` after the bias row and result.
The reconstruction fixes the four-stage order and engine count. It does
not infer SRAM capacity, bank conflicts, when to change the L2 strides
1024/256, dependency timing or engine selection.
Cycle estimates, event masks, cache and alias modes, several
common and DMA extension words, coefficient tail defaults and PE/NE mode
bits remain observed settings. Byte parity cannot establish their semantics
or whether any could safely be omitted.

## Reproduce without hardware

```sh
cmake -S . -B build-phase2 -DFREEANE_BACKEND=ORACLE -DBUILD_TESTING=ON
cmake --build build-phase2
ctest --test-dir build-phase2 --output-on-failure
```

`h13g-linear-bytes` checks full-stream fingerprints for six pitch pairs,
including the maximum and asymmetric cases. Before removing the old
implementation, we compared all 2,304 bytes for each of the 51,345 distinct
padded pitch pairs ≥ 768 (489 N values × 105 K values). All matched. The
same schedule also verified bit-exact on base M1 down to 32×32 and
asymmetric 32×4096 / 16384×32 pitches.

On base M1 the tiled backend passed 161 supported llama.cpp MUL_MAT
cases. SmolLM2-135M-Instruct F16 generated the same 32-token completion
as CPU with 6,816 device submissions. Dense CPU comparisons included
M=2, N=16385, K=4097 and M=2, N=33, K=8193. The exhaustive check covered
command bytes; hardware testing sampled shapes.
