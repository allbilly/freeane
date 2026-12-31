# Chained-head ERANGE — offline identification

Last capture ended wedged; no hardware submissions were run for this
investigation. All evidence below is offline: FreeANE generators,
the driver source, and the kernel IOMMU/DART source in `/home/asahi/linux`.

## Symptom

Double-confirmed `--chain-head` (69 tasks) across multiple boots (driver selection corrected below):

```
FreeANE register submit: Numerical result out of range
FreeANE: attention failed (69 tasks)
```

Subsequent encoder construction then fails at BO init
(`aneforge: compile failed`), proving the driver `wedged` flag was set.

## Tested hypothesis: 192 KiB banks 6/7 -> `iommu_map_sgtable` ERANGE

**Rejected.** Offline probe of `head_program(false/true)`:

```
chain=0 tasks=23 command=15736 data=2176 offset(tsk)=15744 bar0=17921 bank67=65536
chain=1 tasks=69 command=47480 data=2176 offset(tsk)=47488 bar0=49665 bank67=196608
```

`ane_check_sizes` compiled against the actual `~/ane_driver/ane_submit.h`:

```
23 tasks: 0
69 tasks: 0
linked TileDMA 8x504/4608: -95   (-EOPNOTSUPP, the installed guard)
```

The 69-task envelope passes. Reserve also passes: `vm_base=0x4000`,
`vm_size=0xe0000000` (~3.75 GB), 48 pages for a 192 KiB bank. And a
mapping failure in `ane_dart_confine` returns `-EIO` (mapped != size)
and does **not** set `wedged` — so a mapping ERANGE cannot explain the
observed wedge.

## Proven path: TM-run fault, then drain ERANGE

`wedged` is set only by `ane_tm_wedge()` inside `ane_tm_run`
(`~/ane_driver/ane_tm.c`). The only `-ERANGE` reachable from
`ane_tm_run` is `ane_dart_drain_fault()` after a DART fault:

- `ane_dart_scratch_slot()` returns `-ERANGE` when the fault IOVA is
  outside `[vm_base, vm_base + iova_span)`.
- `iommu_map()` in the drain returns `-ERANGE` from
  `dart_map_pages()` when `paddr >> oas` (oas = 36 for T8103).

So a hardware DART fault occurred during the 69-task execution, and
the drain then failed with `-ERANGE`, wedging instead of returning
the contained `-EIO`.

## Program structure verified offline

Decoded 69-task chain: all `tid`/`eon`, NextPointers, dependencies
rebased per tile, and query/output offsets `tile * 65536` (locals 4
and 22 only) are correct; task offsets are monotonic. The only
differences from the single-tile program are the tile-boundary
header fields and the bank 6/7 tile offsets.

## Captured evidence (2026-12-30 00:47)

Baseline gate passed (`0 bad of 18432`), hybrid `--strict` control passed
(encode 64.01 ms, max NRMSE 0.3326%). One diagnostic attempt failed with:

```
tm wedged: err=-34 finish=0x0 last_info=[0x3400000,0x5400000] (q4 nid=0x40 tasks=69)
```

`err=-34` is `-ERANGE`. Neither line reported the required final event
`0x05400044` (NID 0x40, task 68). The last observed events do not
identify the instruction or tile that caused the fault.

## Second capture and driver identity correction (2026-12-30 01:13)

The same wedge recurred after a passing baseline and hybrid control.
The previous conclusion that IAS masking failed is withdrawn. The SHA
checked after reboot belonged to a different file from the running module:

| Kernel 7.3.8+ location | SHA-256 prefix | GNU build ID |
| --- | --- | --- |
| `extra/ane.ko` (Dec 21, selected by `modinfo -n ane` and `modules.dep`) | `d14cb615` | `496a59e707d68e1bb6477d6da46b3610cf00cff8` |
| `extra/ane/ane.ko` (matches local build) | `853972b2` | `7897ed7c35e3a3a2904971ef690d9f300ce12eda` |

`/sys/module/ane/notes/.note.gnu.build-id` matched the first row.
Its `ane_dart_faulted` disassembly combines both address words and stores
all 64 bits (`orr` at 0x2990, `str` at 0x2994). It lacks the `DART drain
failed` format added by `3b11b3f`. This explains the missing log. Neither
capture establishes that `6bcf2d0` ran. The ignored stream-15 NO_TTBR
message was already in the pre-capture log; do not use it as the fault IOVA.

## Verified driver capture (2026-12-30 01:40)

`docs/results/chained-head-capture-20261230-0140/driver.txt` confirms
the live build matched `e20a88d4…`. DART bank 0 reported `0x80000004`
(T8020 NO_PTE), raw and masked IOVA `0x3e00`. The 16 KiB page starts at
zero, below VM base `0x4000`. `stage=scratch_slot` refused it before
mapping. Keep page zero protected. IAS masking cannot fix this fault.

The old chain's only nonterminal tasks with `Bindings.te=0` were 22
and 45. Their NextPointers were `0x3e00` and `0x7c00`. The first exactly
matches the fault, consistent with fetching a relative offset without
the BAR 0 base. The generator now sets bit 23 for every link instead
of clearing it on every bank 7 output. Only bytes `0x3b22` and `0x7922`
changed (XOR `0x80`). The regression test failed at task 22 before
the change and passed after it.

## Hardware validation (2026-12-30 01:44–01:45)

After unbind/bind reclaimed eight mappings, the link fix allowed the
chain to complete without a kernel fault. The 01:44 transcript failed:
host FP16 pointers advanced by 65536 elements instead of 65536 bytes,
skipping tile 1 and accessing beyond the allocation for tile 2.
Using 32768 elements on both input and output fixed the transcript.

`docs/results/chained-head-capture-20261230-0145/` records a clean
baseline, empty kernel diff and strict pass for both paths. Chained
encode/total was 64.47/148.83 ms versus 64.93/149.62 ms single-tile,
both max NRMSE 0.3326%. Keep the default unchanged pending repeated
performance measurements.

## Chained-head profile (01:45 diagnostic)

Both JFK rounds logged 69 tasks for each of layers 1–3. The
[per-window CSV](results/chained-head-capture-20261230-0145/profile.csv)
includes seven windows per round. Excluding the first two warmups in
each leaves ten samples. Register stage times sum across layers 1–3.

| Stage (ms) | Median | p90 |
|---|---:|---:|
| Head copy | 0.530 | 0.533 |
| Head execution | 8.129 | 8.201 |
| Merge | 0.729 | 0.755 |
| Encoder | 64.465 | 67.660 |
| Wall | 148.827 | 154.295 |

The median wall time was 0.79 ms below the paired single-tile control.
One diagnostic cannot establish a repeatable speedup. The control's
raw logs have since been overwritten, so the comparison uses its
[recorded summary](results/chained-head-capture-20261230-0145/hybrid-control.txt).
To regenerate from the original local logs:

```bash
python3 scripts/whisper_profile.py \
  .ci/results/ggml-tiny.en-hybrid-chain-head-native-registers-{1,-1}.log \
  --register --csv docs/results/chained-head-capture-20261230-0145/profile.csv
```

## Current status (after the 01:44–01:45 diagnostic)

The diagnostic passed: clean baseline, empty kernel diff and `--strict`
for both chained and single-tile paths. The default remains single-tile
pending repeated performance measurements; do not change it on this
single diagnostic.

1. For Whisper profiling, recover per [ane-recovery.md](ane-recovery.md),
   gate, then use single-tile hybrid `--strict` with chaining disabled.
   Stop on any fault. Keep this separate from the diagnostic session.
2. Chained-head attempts are permitted only through
   `bash scripts/chained-head-capture.sh`, which enforces the baseline
   gate, a hybrid `--strict` control, pre/post dmesg, and exactly one
   attempt via `FREEANE_CHAIN_HEAD_DIAGNOSTIC=1`. Never retry a failed
   submission. Direct `--chain-head` use is hard-disabled in
   `scripts/ci_fused.py`.
3. If a future diagnostic fails, compare the aligned IOVA and page size
   with the actual VM window. Outside implicates `ane_dart_scratch_slot`;
   inside, check `stage=reserve` vs `stage=iommu_map`. Compare `raw` and
   `iova` in the first fault log to assess the IAS mask. Keep confinement
   intact. For a contained fault (`-EIO`), stop as well: scratch data
   cannot validate output. Correlate bank/status/IOVA with per-job
   mappings and offline task access ranges, including strides and final
   bytes, before changing the generator.
4. A clean run requires no DART fault, matching completion, and strict
   numerical parity. Only then consider a separate gated performance
   study. Masking can affect containment; it cannot explain the original
   bad access.
