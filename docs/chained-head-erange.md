# Chained-head ERANGE — offline identification

Device wedged (refcount 1); no hardware submissions were run for this
investigation. All evidence below is offline: FreeANE generators,
the driver source, and the kernel IOMMU/DART source in `/home/asahi/linux`.

## Symptom

Double-confirmed `--chain-head` (69 tasks) on both the Dec 21 and the
Dec 29 (`3b11b3f`) drivers:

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

## Candidates (unproven without a kernel log)

1. **Driver drain masking (defensive, likely):** `ane_dart_faulted()`
   reads the unmasked 64-bit DART error address, while the kernel
   masks IOVAs with `dart_domain->mask` (ias = 32). The driver drain
   does not mask before `ane_dart_scratch_slot`'s vm-window check, so
   a fault IOVA with `addr_hi` set (or not an absolute IOVA) becomes
   `-ERANGE` + wedge instead of a contained fault.
2. **FreeANE tile-boundary header (candidate):** tile-first tasks
   23 and 46 have `header[2] = 1024` where the single-tile first task
   has `1032` (bit 3). The only other changes are the bank 6/7
   tile offsets on locals 4/22.

`dmesg` is not readable here (`Operation not permitted`), so the
fault bank/status/IOVA are unknown. `--chain-head` stays hard-disabled
in `scripts/ci_fused.py` until a reboot with sudo captures the kernel
log for one double-confirmed attempt, or the drain masking is fixed
and retested with a passing baseline gate.

Prepared next step (verified offline, hardware blocked on sudo/reboot):
`scripts/chained-head-capture.sh` — pre/post `sudo dmesg`, baseline gate
(`0 bad of 18432`), hybrid `--strict` control, then exactly one
diagnostic `--chain-head` attempt via `FREEANE_CHAIN_HEAD_DIAGNOSTIC=1`
(the only exception to the hard-disable; `ci_fused` still sets both
`FREEANE_H13G_CHAIN_HEAD` and `_CONFIRM`). Output lands in
`docs/results/chained-head-capture-<timestamp>/`.

## Captured evidence (2026-12-30 00:47)

Baseline gate passed (`0 bad of 18432`), hybrid `--strict` control passed
(encode 64.01 ms, max NRMSE 0.3326%). One diagnostic attempt failed with:

```
tm wedged: err=-34 finish=0x0 last_info=[0x3400000,0x5400000] (q4 nid=0x40 tasks=69)
```

`err=-34` is `-ERANGE`, `finish=0x0` means no TM line completed, and
`last_info` low byte is 0 (not `td_count-1 = 68`). The device wedged
again; a reboot is required. The `DART drain failed` line was not in
the diff, so the fault IOVA/status/bank are still not captured.

## Decision: fix belongs in the driver drain

`header[2]` bit 3 is a LogEvents mask and tile offsets are verified
within mapped banks, so FreeANE's tile-boundary header is not the
likely fault cause. The `-ERANGE` originates only in
`ane_dart_drain_fault`, whose fault IOVA was read unmasked. Driver
fix applied offline (`~/ane_driver/ane_dart.c`): mask the DART fault
address to the T8020 32-bit IAS (`& 0xffffffff`), matching the kernel's
`dart_domain->mask`. `make test` passes. Install + baseline gate +
one diagnostic attempt (after reboot) is still required to prove it.

## Second capture (2026-12-30 01:13, fixed driver)

The masking fix was installed (SHA `853972b…`, differs from
`b240785f…`), baseline passed, and the diagnostic attempt wedged
identically: `err=-34 finish=0x0 last_info=[0x3400000,0x5400000]
tasks=69`. **Masking is disproven** — the `-ERANGE` is not from
`addr_hi`. Next step: `ane_dart_drain_fault` refuse path now logs at
`dev_err` (`fault drain refused at %#llx: %d`, commit `8213e57`) so
the next capture shows the fault IOVA and whether it is a
`scratch_slot` range failure or an `iommu_map` PA failure. The device
is wedged again; recover via unbind/bind, then reboot to install
`8213e57`, baseline gate, one diagnostic attempt.
