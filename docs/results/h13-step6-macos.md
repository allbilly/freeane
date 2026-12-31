# Step 6 PE-heavy compiler-provenance run on macOS (2026-12-31)

Local run on this Mac (arm64, macOS 27.3.1), following
[docs/results/h13-step5-macos.md](h13-step5-macos.md). No HWX
execution, no sudo, no hardware submission.

## Source

`~/Apple-Neural-Engine` `ci/h13-batch` local commit `95cbe14`
(ahead 2 of `origin/ci/h13-batch` `4387075`, unpushed):

- `silicon/h13_step6.py`: 14 MIL cases — staged softmax (3 shapes),
  staged layernorm/rmsnorm, GELU alone, explicit two-source
  `add(x, y)` (5 shapes), and `add` fused with GELU (2 shapes).
  Compile-only through the offline ANECompiler bridge; retains
  each HWX plus a JSON manifest (`hardware_execution=False`).
- `.github/workflows/h13-compiler.yml`: Step 6 compile step wired in.

Bridge: ANECompiler version 10.305.1.

## Result

All **14/14 cases compiled** (exit 0). Distinct decoded register
values per case group (`scripts/decode_hwx_all.py`):

| Cases | Tasks | `0x002c` | `0x0030` | `0x4824` stride | `0x0028` tile height |
|---|---|---|---|---|---|
| staged softmax | 7 | 0, 9, 38 (`0x26`) / 8 | 0, 16 | 0, 16, 32 | 1, 4, 32, 64 |
| staged layernorm / rmsnorm | 6 | 0, 9, 38, 84 (`0x54`) | 0, 16 | 0, 16, 32, 1024 | 4, 32 |
| GELU alone | 1 | 0 | 0 | 0 | 1, 64 |
| two-source `add` | 1 | 6, 8, 9 | 0 | 96, 512, 1024, 1056 | 1, 32, 64 |
| `add` fused with GELU | 2 | 0, 68 (`0x44`) | 0 | 0, 64 | 32, 64 |

Per-task example (staged softmax 32×768): reduce tasks emit
`0x002c = 38` (`patch_w_exp` 6, `patch_h_exp` 2) with tile height
4; `sub`/`real_div` two-source tasks emit `0x002c = 9`
(`patch_w_exp` 9) and `0x0030 = 16` (Src2 W broadcast) with
`0x4824` stride 32 bytes. Plain `add(32×768)` emits `0x002c = 9`,
`0x0030 = 0`, stride 1024 bytes.

## Conclusions (candidate decoding only)

- PE-heavy MIL **does** emit `0x002c`/`0x0030`: patch exponents vary
  by task/geometry (`6`, `8`, `9`, `38`/`0x26`, `68`/`0x44`,
  `84`/`0x54`), and `0x0030 = 0x10` (Src2 W broadcast) appears only
  on staged-reduction two-source tasks. The patch-byte choice is
  therefore a compiler heuristic, not a single cap — but `0x36`
  (54) never appears in 14 cases, so the patch-limit todo is only
  narrowed, not closed.
- No transpose bits (`0x100`/`0x200`) and no C-to-W (`0x400`) are
  emitted anywhere in Steps 5–6; transposes are handled via
  layout/strides. Bits 8/9/10 remain candidate-only.
- No stride-288 pair and no nonzero pads (`0x0028` pad_top/
  pad_bottom are 0 in every task) — cross-swap and padding todos
  stay open.

All decoded fields remain candidate-only pending Asahi hardware
proof. The four open compiler-provenance items in `todo.md` stay
open; this run narrows patch/broadcast evidence with genuine
ANECCompile captures.
