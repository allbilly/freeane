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
The script is diagnostic only and does not submit commands.

Field references: `allbilly/ane`'s `experimental/m1_register_map.md`,
`experimental/ane_hwx_regs.h` (H13) and `examples/{conv,sigmoid}.py`.
SrcDMA format uses the H13 struct's word 14 (descriptor offset 0x1a4
relative to 0x16c), consistent with the emitted packet. The markdown
address 0x138a4 is outside that packet. KDMA cache hints follow the map;
the H13 struct groups those bits differently.

**Coverage limits.** In these two fixtures 29 distinct addresses have
nonzero bits outside the documented fields. These include Common padding
and layout controls, extra L2 stride-like words, KDMA prefix and tail,
SrcDMA words 1 and 16, DstDMA control bits, PE PreScale's upper half,
KernelCfg bit 16 and MACCfg bit 20. Keep those values unchanged until a
controlled experiment establishes their roles. A zero unknown mask only
means the observed set bits fit the map. It cannot validate field semantics.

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
