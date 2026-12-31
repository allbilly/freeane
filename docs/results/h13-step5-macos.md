# Step 5 compiler-provenance run on macOS (2026-12-31)

Local run on this Mac (arm64, macOS 27.3.1). No HWX execution, no
sudo, no hardware submission. The hosted `h13-compiler` run
`52938944825` (`ci/h13-batch` `4387075`) completed **failure**: both
macos-15/26 compile jobs were cancelled and the drift job failed, so
this local run replaces waiting on that queue.

## Source

`~/Apple-Neural-Engine` `ci/h13-batch` local commit `c343dc9` (ahead
1 of `origin/ci/h13-batch` `4387075`, unpushed — no GitHub credentials
in this session):

- `silicon/h13_step5.py`: 17 MIL cases — all four matmul
  `transpose_x`/`transpose_y` combinations at widths 1/256, exp width
  sweep 48/63/65/1023/1024/1025, and 3 fused transpose+add cases.
  Compile-only through the offline ANECompiler bridge; retains each
  HWX plus a JSON manifest (`hardware_execution=False`).
- `.github/workflows/h13-compiler.yml`: Step 5 compile step wired in
  after `h13_batch`.

The previously recorded `b615e47` commit never existed locally or on
the remote; this module supersedes that stale reference. No macos-14
fallback dispatch was added.

Bridge build: `xcrun clang++ -std=c++17 -fblocks -framework Foundation
-F/System/Library/PrivateFrameworks -framework ANECompiler
silicon/h13_bridge.mm` — ANECompiler version 10.305.1.

## Result

All **17/17 cases compiled** (exit 0). Each HWX was decoded with
FreeANE `scripts/decode_hwx_all.py`; distinct register values per
case group:

| Cases | Tasks | `0x002c` | `0x0030` | `0x4824` stride | `0x0028` tile height |
|---|---|---|---|---|---|
| 8 matmul transpose combos | 1–2 | 0 | 0 | 0 bytes | 1 |
| 6 exp width sweep | 1 | 0 | 0 | 0 bytes | 1 |
| fused w1, tx=1, ty=0 | 2 | 0, 68 (`0x44`) | 0 | 0, 16 bytes | 1, 64 |
| fused w256, tx=0, ty=1 | 3 | 0, 8 (`0x08`) | 0 | 0, 528 bytes | 1, 64 |
| fused w256, tx=1, ty=0 | 2 | 0, 8 (`0x08`) | 0 | 0, 528 bytes | 1, 64 |

## Conclusions (candidate decoding only)

- Matmul transpose flags do **not** emit `0x0030` transpose bits in
  any combination; the compiler handles transposes via layout/strides,
  not PE flags. Bits 8/9/10 remain candidate-only.
- The exp width sweep emits `0x002c = 0` at every width — no
  `0x26` vs `0x36` patch-byte variation. The two-source patch-limit
  todo stays open; discriminating cases need PE-heavy MIL
  (softmax/GELU two-source graphs), not unary reductions.
- Fused transpose+add does emit nonzero `0x002c` and `0x4824`
  (16/528 bytes), but no stride-288 pair, so the compiler
  cross-swap claim stays unproven.

All decoded fields remain candidate-only pending Asahi hardware
proof. The four open compiler-provenance items in `todo.md` stay
open; this run adds a tested, wired Step 5 module and a negative
result for matmul-transpose/unary-sweep discriminators.
