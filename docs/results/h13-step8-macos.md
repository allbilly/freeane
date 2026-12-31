# Step 8 channel-reduce, softmax-reduce and mul-sweep compiler-provenance run on macOS (2026-12-31)

Local run on this Mac (arm64, macOS 27.3.1), following
[docs/results/h13-step5-macos.md](h13-step5-macos.md),
[docs/results/h13-step6-macos.md](h13-step6-macos.md) and
[docs/results/h13-step7-macos.md](h13-step7-macos.md). No HWX
execution, no sudo, no hardware submission.

## Source

`~/Apple-Neural-Engine` `ci/h13-batch` local commit `c8dd3d8`
(ahead 4 of `origin/ci/h13-batch` `4387075`, unpushed):

- `silicon/h13_step8.py`: 20 MIL cases — channel-axis
  `reduce_mean`/`reduce_sum` (C sweep), `softmax` fused with a
  channel `reduce_mean` (C sweep), single-source `mul(x, x)`
  sweeps, and pad-free `conv` (kernel 1 and 3). Compile-only
  through the offline ANECompiler bridge; retains each HWX plus
  a JSON manifest (`hardware_execution=False`).
- `.github/workflows/h13-compiler.yml`: Step 8 compile step wired in.

Bridge: ANECompiler version 10.305.1.

## Result

All **20/20 cases compiled** (exit 0). Decoded distinct register
values per case (`scripts/decode_hwx_all.py`):

| Cases | `0x002c` | `0x0030` |
|---|---|---|
| channel `reduce_mean`/`reduce_sum` | 0, 4, 5, 6 | 0, **1024 (`0x400`)** |
| `softmax` + channel `reduce_mean` | 0, 4, 5, 6, 22 | 0, 128, **1024**, **1281 (`0x501`)** |
| `mul(x, x)` sweeps | 23, 38, 53 | 0 |
| `conv` pad 0 | 0 | 0 |

## Conclusions (candidate decoding only)

- **Transpose bits 8 and 10 positively captured.** Channel-axis
  reductions emit `0x0030 = 0x400` (out C-to-W) for every C >= 2,
  and `softmax` fused with a channel reduce emits `0x501` (Src1
  transpose + C-to-W + Src1 W broadcast) for C >= 4. Bit 9
  (`0x200`, Src2 transpose) still never emits in any fused form
  tried (softmax+add/mul/transpose, reduce+transpose).
- **`0x36` never emits.** `mul(x, x)` sweeps (84 additional
  H/W/C combinations plus the 6 Step 8 cases) give hi 3 only at
  W 32 with lo 5 (`0x35`); hi saturates at 2 for H >= 3. The
  compiler's patch-byte choice appears to cap hi at 2 when lo
  is 6, consistent with the documented `hi <= 8 - lo` cap for
  two-source tasks; `0x36` remains hardware-only evidence.
- **`conv` pads cannot come from HWX exports.** Pad-free `conv`
  compiles, but `conv` with any nonzero `pad` is rejected by
  ANECCompile on both `h13` and `h13g` targets (all pad
  encodings tried: int32/int64/uint64/fp32, const statement and
  inline literal, pad_type `custom`/`same`/`valid`). Pads stay
  decode-only/candidate-only; the CoreML runtime path accepts
  padded `conv`, but ANECCompile does not export it.

All decoded fields remain candidate-only pending Asahi hardware
proof. The four open compiler-provenance items in `todo.md`
stay open; this run closes the compiler-capture gap for
transpose bits 8/10 and adds definitive negatives for bit 9,
`0x36`, and nonzero pads.
