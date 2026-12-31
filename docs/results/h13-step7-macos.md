# Step 7 transpose and stride-288 compiler-provenance run on macOS (2026-12-31)

Local run on this Mac (arm64, macOS 27.3.1), following
[docs/results/h13-step5-macos.md](h13-step5-macos.md) and
[docs/results/h13-step6-macos.md](h13-step6-macos.md). No HWX
execution, no sudo, no hardware submission.

## Source

`~/Apple-Neural-Engine` `ci/h13-batch` local commit `85f571e`
(ahead 3 of `origin/ci/h13-batch` `4387075`, unpushed):

- `silicon/h13_step7.py`: 17 MIL cases — standalone `transpose`,
  `transpose` fused with `add` (8 shapes), `add(x, transpose(y))`,
  and plain/broadcast `add` at widths 144/288/32×144.
  Compile-only through the offline ANECompiler bridge; retains
  each HWX plus a JSON manifest (`hardware_execution=False`).
- `.github/workflows/h13-compiler.yml`: Step 7 compile step wired in.

Bridge: ANECompiler version 10.305.1.

## Result

All **17/17 cases compiled** (exit 0). Decoded distinct register
values per case (`scripts/decode_hwx_all.py`):

| Cases | `0x002c` | `0x0030` | `0x4824` stride | `0x0028` tile height |
|---|---|---|---|---|
| standalone `transpose` | 0 | 0 | 0 | 1 |
| `transpose`+`add` sweep | 0, 8, 23, 38, 53, 68 | 0 | 0, 64, 128, 256, 512, 12320 | 1, 32, 144, 256, 512, 768 |
| `add(x, transpose(y))` | 0, 53 | 0 | 0, 80 | 1, 768 |
| `add` width 144 (full) | 8 | 0 | **288** | 1 |
| `add` width 144 (broadcast) | 0, 8 | 0, 16 | 0, **16** | 1 |
| `add` width 288 | 9 | 0 | 576 | 1 |
| `add` 32×144 | 38 | 0 | 128 | 32 |
| `add` 32×144 (broadcast) | 0, 38 | 0, 32 | 0, **288** | 1, 32 |

## Conclusions (candidate decoding only)

- **Stride-288 compiler pair found.** Matching width 144, full-width
  second source emits `0x4824` stride 288 bytes; the broadcast
  variant emits 16 bytes. The 32×144 broadcast case also emits
  stride 288 with `0x0030 = 32` (Src2 H broadcast). This is the
  genuine ANECCompile cross-swap pair the todo required — as
  candidate decoding, pending Asahi hardware proof.
- `transpose` MIL compiles, but the compiler **never emits
  `0x0030` transpose bits** (`0x100`/`0x200`) or C-to-W (`0x400`)
  in any of the 17 cases; transposes are handled via layout/strides.
  Bits 8/9/10 remain candidate-only.
- `0x002c` reaches `53` (`0x35`, w-exp 5 / h-exp 3) and `68`
  (`0x44`), but **never `0x36`** (54) in Steps 5–7. The patch-limit
  todo stays open; the emission cap appears consistent with the
  documented `hi` cap (`hi <= 8 - lo`), not a proven hard limit.
- Pads remain 0 in every task. Five attempted `conv` MIL forms
  were rejected by the bridge (no accepted conv syntax found), so
  nonzero-pad evidence still requires a working conv capture.

All decoded fields remain candidate-only pending Asahi hardware
proof. The four open compiler-provenance items in `todo.md` stay
open; this run closes the *compiler-pair existence* gap for the
stride-288 item (evidence only) and adds a negative result for
transpose-bit and `0x36` emission.

## Conv follow-up (2026-12-31)

Additional `conv` attempts using the exact `whisper_mil.inc` form
(separate `const` statements, `pad_type` `"custom"`,
`pad = [0, 0, 1, 1]`, `strides`/`dilations`/`groups`, weight via
`BLOBFILE` and via literal) all returned `InvalidMILProgram` from
the bridge, as did variants dropping `dilations`/`groups` and an
inline `pad_type`. The already-dumped Whisper staged HWX decode
also shows `pad_top`/`pad_bottom` = 0 in all 1672 tasks, including
the `conv1`/`conv2` segments. Nonzero-pad evidence therefore
still requires a valid `conv` MIL source (e.g. coremltools-generated
MIL) or stays decode-only/candidate-only.
