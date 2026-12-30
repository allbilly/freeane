# Known issue: large FP16 weight tiles slow down on base M1 Asahi

> Historical research from [Apple-Neural-Engine at 6d48f12](https://github.com/allbilly/Apple-Neural-Engine/tree/6d48f120991948efb56ef4ba4cccbc4746bafed8).
> Relative tool paths and commands assume that checkout unless stated otherwise.
> Hardware procedures require fresh review and approval. Never repeat either one-shot probe.


**Mitigated in the Linux runtime.** [`freeane_prepare`](../src/freeane.cpp)
splits output columns so `2 × padded N × padded K ≤ 64 MiB` per tile.
Keep this cap. It applies even at M=32. The [SmolLM2 prefill gap](performance.md#asahi-prefill-plan)
occurs with much smaller tiles.

| M1 host timing | 72 MiB whole | 64+8 MiB split |
|---|---:|---:|
| [Asahi, matched inputs](#matched-boundary-timing) | 4.706 ms | 2.475 ms |
| [macOS, service-compiled MIL, mask 0](macos-measurements.md#paired-capture-predictions) | 2.199 ms | 2.467 ms |

Splitting helped on Asahi and cost time in the macOS experiment. Compare
within each row: the macOS compiler's physical tile boundaries were hidden.
The same logical matrix can produce different device programs. These runs
cannot establish an OS-specific cause or justify adding the cap to macOS.

## Remaining work

**Cross-OS comparison.** Establish whether both backends can submit the
same compiled program (HWX) on the same physical M1. Record SHA-256 for
HWX, packed weights, inputs and outputs. Verify the executed descriptors,
layout, padding, tiling and submission order; document relocations and any
recompilation. If equivalence cannot be verified, report separate backend
observations. Compare whole and split plans separately across OSes.

**Cause on Asahi.** Once [calibrated Linux counters](https://github.com/allbilly/ane_driver/blob/main/docs/h13-counters.md)
are available, connect live Batch E capture to the
[offline join](#batch-e-attribution-pending-calibration). Keep C excluded
from matched execution. Test onset and split recovery on holdouts and
report misses without widening bounds.

Before either experiment, freeze predictions, timing boundaries, warmups,
repeats and acceptance criteria. Obtain separate review and approval for
hardware trials. Check output bits against the same reference.

## Matched boundary timing

**Matched boundary timing (host time only, no counters).** The
[archive](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/t6_boundary.json) from `python3 -m silicon.t6_boundary`
uses one W fixture, identical input and checked outputs, 21 interleaved
repeats. The capped and uncapped medians were close through 65 MiB
(ratios 0.99, 0.96, 1.03). Uncapped is 1.39× at 68 MiB and 1.90× at 72 MiB;
capped stays flat per MiB. The 63 and 64 MiB controls, both single-tile,
already differ by up to 4%, so only the larger ratios exceed noise. This
validates the cap as a timing workaround between 65 and 68 MiB. It does not
identify the mechanism, the exact onset, or counter values, and it does not
justify relaxing the cap.

## Historical measurements and frozen predictions

Earlier knee estimates below refer to individual sweeps. They do not
establish an exact boundary or a common executable across platforms.

#### Large weight buffers on base M1

[FreeANE `1f6a92b`](https://github.com/allbilly/freeane/commit/1f6a92b)
caps each padded FP16 weight tile at 64 MiB. At K=4096 this limits N
to 8192 columns per tile. Record actual tile sizes and submission counts:
a logical 72 MiB projection on the capped runtime no longer tests a
single 72 MiB buffer. This mitigation is separate from splitting K to
avoid numerical overflow.

An independent check of [FreeANE's weight-buffer measurements](https://github.com/allbilly/freeane/blob/e7c442eb69bdcde29879351ac820e61cc5bbd1a9/docs/performance.md#sram-capacity-bank-conflicts-strides-and-engine-utilization)
used runtime `2fb6952` on Linux `7.1.13+`, CPUs 4–7. Each projection has
32 rows, dense ±1 weights and 31 active unit inputs per row. This keeps
the scaling bound identical across tiles and permits exact integer sums.
One prepared call and two half-width calls alternated order over 32
timed pairs per shape after four warmups. Every call was checked against
the independent sums, including 276,824,064 timed output words over
1,344 submissions. Times exclude preparation, joining tiles and validation.

Median whole time divided by median split time (above 1 favors splitting):

| K | Weight MiB | [Forward](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_weight_split_1.json) | [Reverse](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_weight_split_2.json) |
|---:|---:|---:|---:|
| 4096 | 60 | 0.93 | 0.93 |
| 4096 | 64 | 0.94 | 0.95 |
| 4096 | 68 | 1.24 | 1.23 |
| 4096 | 72 | 1.55 | 1.52 |
| 3072 | 60 | 0.95 | 0.95 |
| 3072 | 66 | 1.06 | 1.06 |
| 3072 | 72 | 1.41 | 1.35 |

Run `python3 -m silicon.weight_split silicon/m1_weight_split_1.json` offline.
For fresh data after a pinned `make test-hw`, use
`taskset -c 4-7 python3 -m silicon.weight_split build/split.json --capture build/hw.so`
and repeat with a new filename and `--reverse`. At K=4096 and 72 MiB,
the fit predicted 4.65 ms for one call versus 7.69 and 7.99 ms measured.
`schedule.py --calibration` flags buffers above 64 MiB and estimates two
aligned calls separately. Changing tile boundaries can change scaling for
general weights. These wall times cannot isolate banking, DMA or tile stalls.

A matched control isolates the tile cap from runtime revisions. The new
tiled runtime `e7c442e` was prepared twice from identical sources: the
capped build enforces `tile_n <= 8192` at K=4096; the control changes only
`tile_n` back to `max_n`. Both received 32 alternated repeats after four
warmups at M=32 with the same exact-integer ±1 fixture and independent
output checks. [Matched archive](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_cliff_matched.json) and
[historical archive](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_cliff_historical.json) record every
plan, submission stage and output hash. Both validate with
`python3 -m silicon.cliff_compare ARCHIVE`:

| N (K=4096) | Weight MiB | Capped tiles | Capped wait / total µs | Matched uncapped wait / total µs | Matched ratio |
|---:|---:|---|---:|---:|---:|
| 8192 | 64 | [8192] | 1579.50 / 2107.18 | 1581.27 / 2062.04 | 1.022 |
| 8704 | 68 | [8192, 512] | 1700.73 / 2482.72 | 2779.86 / 3371.57 | 0.736 |
| 9216 | 72 | [8192, 1024] | 1799.60 / 2577.45 | 4141.74 / 4814.36 | 0.535 |

At 64 MiB both builds use one submission and perform similarly. Above the
cap, the capped build splits into two submissions; the matched uncapped
control remains one submission and slows further. The per-tile capped
wait medians are `(1580.50 + 120.14)` and `(1581.54 + 217.16)` µs across the
two submissions, so the second, smaller tile's wait is much smaller than
the first tile's. The earlier comparison against old runtime `2fb6952`
had totals 2110.43/2462.74/2752.80 µs capped versus
4332.99/5729.20/7284.96 µs uncapped (ratio 0.487/0.430/0.378). At
64 MiB the old-runtime uncapped total was 4332.99 µs with summed wait
1578.73 µs, versus the new-runtime uncapped control total 2062.04 µs
with summed wait 1581.27 µs: about 2.27 ms of extra time outside submission
wait confounded the old-versus-new comparison. The matched pair removes
that runtime change and localizes the cliff to the tile split. These are
host wall times and driver stages only; no DMA, compute or stall counter
was measured.

### Internal timing evidence and experiment design

`python3 -m silicon.timing_audit` reads sysfs and the archived timing CSV,
then emits proposed shapes and required measurements. It opens no accelerator.
On the baseline `7.1.13+` module (`1c5abd6718070306f325c2c1d5908556eb0d2334`)
the profiling parameters were absent. Linux perf listed the two Apple CPU
PMUs and breakpoint, kprobe, software, tracepoint and uprobe sources.
No ANE PMU was listed. Tracefs `available_events` was permission-denied;
the set of kernel tracepoints remains unknown.

The [ANE guide's telemetry catalog](https://github.com/sbryngelson/ane-guide/blob/5af1ce4710ba550059ac65e5bdaa1479717942d5/part-8-system-internals/33-telemetry.md#counter-block-geometry)
identifies 24 per-descriptor counter names, including `kANE_DMA_READ_BYTES`,
`kANE_L2_READ_STALL_CYCLES` and `kANE_L2PE_INPUT_STALL_CYCLES`. It reports
that the counter values could not be read. These names are leads for
instrumentation; they establish neither availability on T8103 Linux nor
the cause of the measured slowdown.

The standalone profiling source (`~/ane_driver/ane_tm.c` at `167f90a`)
uses host `ktime_get_ns()` around enqueue, push, idle polling, IRQ drain and
release. `tasks` copies the requested descriptor count. Both IRQ queues
are drained after polling; `TM_IRQ_TMST` is read and discarded.
`~/omarchy-ane` at `3da7be74`, `ane/src/ane_tm.c`, retains the last
raw tick only, with unknown units. Neither interface provides a calibrated
per-task timeline. No module swap or register access was performed.

The [linear CSV](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_driver_timing.csv) has 1,000 successful
four-task submissions. Drained `(irq0,irq1)` counts were `(3,5)` 996 times,
`(2,4)` twice and `(3,4)` twice. Both last-submission records in
[`pr3905-asahi-tiny-profiled-20261008.json`](https://github.com/allbilly/ane/blob/388a6e689c13ac64e3b7ce9c60b2bb941270c252/whisper/results/pr3905-asahi-tiny-profiled-20261008.json)
also report `(3,5)` for **1,779 tasks**. These counts cannot identify task
boundaries. That receipt explicitly lacks ANE clock and execution duration.

#### Proposed matched experiments

Use the pinned FreeANE `2fb6952` four-task linear path, M=32, one prepared
submission per observation. Shapes below are `(N,K)`. Figures are logical
FP16 surface sizes, excluding constants, scratch and repeated transfers.
Verify actual descriptors, runtime revision, exact outputs and device
placement before collecting data. Use the same bounded input pattern,
alternate forward/reverse order, retain per-submit IDs and control clock,
temperature and other clients. Reject dropped events or ambiguous clock
wraps. Do not start these experiments until their required evidence exists.

| Question | Matched controls | Required observation and decision |
|---|---|---|
| DMA overlap | `(3072,2048)`, `(1536,4096)`, `(4096,1536)` all use 12 MiB weights and 201,326,592 MACs. Input plus output changes from 320 to 352 KiB; the last two reverse direction mix. | Collect transfer byte counts and synchronized DMA/compute busy intervals for the same submission. `busy_overlap` unions each engine's half-open intervals before intersection. Simultaneous ticks above clock uncertainty establish overlap. Zero only supports serialization over completely observed intervals. |
| SRAM banking | `(2048,2048)`, `(2016,2080)`, `(2080,2016)` keep input plus output at 256 KiB. The perturbed pair has identical work, 1/4096 below baseline. | Establish internal pitches and bank mapping independently. Compare conflict cycles per access at matched transfer volume and scheduling. Require the predicted conflict change to repeat on another pitch pair. External row alignment or a latency difference alone is inconclusive. |
| Tile stalls | `(4064,1536)`, `(4096,1536)`, `(4128,1536)` have equal work increments. 4096 is a candidate boundary only. | First verify an actual tile transition. Capture ready, start and finish per tile and dependency or stall reasons. Compare ready-to-start gaps with the adjacent increments, separating DMA waits and compute occupancy. Recenter on a verified boundary if the schedule does not change. |

The interval helper is tested with synthetic ticks only. Existing timing
data supports none of these internal attributions. Keep T6 open until
independent telemetry is available; avoid repeating the 64 MiB sweep.

### Driver submission and completion timing

`make driver-timing` requires a profiling-enabled Asahi module. The
[driver source](https://github.com/allbilly/ane/blob/ec00e48bb3312b5df4a63dfd2fa48a9a42334ac2/kmod/ane_tm.c)
uses `ktime_get_ns()` inside `ane_tm_enqueue` and `ane_tm_execute`.
The submit ioctl is synchronous. The ABI returns no timestamps. When
`/sys/module/ane/parameters/profile_submit` is `Y`, the module exposes
the most recent measurement in `profile_last`. The benchmark never
changes module parameters or reloads a driver.

The probe holds `~/ane.lock` and reads the global snapshot immediately
after **each** successful ioctl, before conversion or the next batch.
Use an exclusive device: the driver has no request ID and another process
ignoring the lock can overwrite the snapshot. The probe requires four
tasks, a successful status, completion events and driver stages fitting
inside the timed host interval. A separate diagnostic run keeps sysfs
read overhead out of the scheduling fit.

`build/driver-timing.json` contains individual samples and per-submission
P50/P95/P99 in ns for each shape. `submission_ns` adds queue register
setup (`enqueue_ns`) and dispatch (`push_ns`). `wait_ns` spans push to
observed idle, including polling and scheduling. `cleanup_ns` adds IRQ
drain and queue release. `unaccounted_ns` includes buffer lookup, locks,
profiling overhead and other ioctl work. None are device cycle counts.
One warmup per shape is excluded. The 33-row case records both batches.

For combined timing on a driver without profiling, run `make build/profile.so`
then `python3 -m silicon.driver_timing build/profile.so`. With profiling
disabled or absent the diagnostic emits only `blocking_ns`; strict mode
fails. On this host the loaded `7.1.13+` module (build ID
`1c5abd6718070306f325c2c1d5908556eb0d2334`) lacked the profile parameters.

#### Base M1 profiling results

On 2026-12-19 the temporary module below passed `make test-hw` with
FreeANE `2fb695284a5e3935ee5d0cda830c4332d1551bc6`: 7,488 exact scaled
outputs twice and 3,072 exact raw FP16 outputs. Kernel logs showed no new
warnings or faults. With `profile_submit=1` and `poll_sleep_us=1`, two
runs recorded [1,000 successful submissions](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_driver_timing.csv).
Each run used 100 calls per shape, excluding warmup. The instrumented
library SHA-256 was `4678b9339deaa5073647cc71bf4fa370336392a19d4df914b68e0a377da64662`.

Per-submission wall times in µs, first run / repeat. Stage columns are
independent medians. M=33 requires two submissions per call.

| M×N×K | Blocking P50 | P95 | P99 | Enqueue | Push | Wait | IRQ drain | Release |
|---|---|---|---|---|---|---|---|---|
| 1×192×192 | 54.94 / 53.08 | 159.33 / 63.03 | 1153.23 / 1488.32 | 6.77 / 6.71 | 0.71 / 0.71 | 34.31 / 33.37 | 8.96 / 8.90 | 0.04 / 0.04 |
| 32×768×768 | 51.66 / 51.60 | 54.93 / 56.92 | 58.73 / 60.35 | 6.67 / 6.67 | 0.67 / 0.67 | 33.67 / 33.71 | 8.75 / 8.75 | 0.04 / 0.04 |
| 33×768×768 | 52.67 / 51.96 | 60.25 / 56.55 | 66.80 / 59.55 | 7.00 / 6.67 | 0.67 / 0.67 | 33.92 / 33.94 | 9.29 / 8.75 | 0.04 / 0.00 |
| 32×1536×768 | 82.37 / 80.06 | 91.76 / 84.79 | 97.18 / 92.78 | 7.17 / 6.63 | 0.71 / 0.67 | 62.62 / 62.08 | 9.92 / 8.71 | 0.00 / 0.00 |

All six small-shape samples exceeding 200 µs spent most of that interval
waiting for observed idle. These timestamps cannot separate scheduling
delays from device execution or identify internal DMA and SRAM stalls.
A separate 240-case warm-call fit on the profiling module gave 1.17%
median, 4.93% P95 and 8.35% maximum relative error on 100 held-out cases.

After unloading the temporary module and running `modprobe ane`, the
installed `7.1.13+` build ID returned to `1c5abd6718070306f325c2c1d5908556eb0d2334`.
`ane_dt` remained loaded. The same pinned `make test-hw` passed again
(7,488 scaled outputs twice, boundary checks and 3,072 raw outputs).
The kernel journal showed no new warnings or faults after rollback.

### Matched runtime comparison and physical calibration

Two matched cliff archives extend the host-window evidence without claiming
internal counters. [The matched archive](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_cliff_matched.json)
compares capped `e7c442e` against an uncapped build of the same runtime
(only `tile_n = max_n` differs), at K=4096 and N=8192/8704/9216 with 32
alternated repeats after four warmups. [The historical archive](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_cliff_historical.json)
retains the earlier comparison against old runtime `2fb6952`. All calls
verified exact outputs; each archive records actual tile metadata,
submission counts and per-submission driver stages. Matched median totals
were 2107.18 vs 2062.04 µs, 2482.72 vs 3371.57 µs and 2577.45 vs 4814.36 µs
(capped/uncapped ratios 1.022, 0.736, 0.535). The historical
0.487/0.430/0.378 ratios are confounded by runtime revisions and extra
host time outside submission wait (about 2.27 ms at 64 MiB: old uncapped
total 4332.99 versus new uncapped control 2062.04 µs at nearly equal wait
medians). The matched comparison isolates the tile-cap cliff and removes
that confound.

`silicon/t6_calibrate.sh` restores baseline `92f1005` on exit and restores the
original runtime-PM control. To repeat, run `bash silicon/t6_calibrate.sh` in an
interactive terminal on the idle host. After loading trial `c1af35e...`,
it executes two unrecorded warmups and five alternating off/on rounds of
three `(32,768,768)` submissions each, then brackets a 6 s idle gap
verified `runtime_status=suspended` and a 182 s gap held active by
`power/control=on` (longer than the 24 MHz 32-bit wrap) with recorded
submissions. Events are recorded only in the on phases and the four gap
bracket submissions, for 19 recorded jobs (209 records plus any stale
events). It then reloads the telemetry module for a fresh ring and records
two alternating repeats of matched capped/uncapped calls at all three
cliff shapes, leaving warmups unrecorded and recording 16 measured jobs
in the 256-record ring. Analysis validates complete snapshots, exact
archive digests, paired recording overhead, fitted clock intervals from
short jobs and gap wrap counts; it reports discontinuities rather than
repairing them. The baseline build ID was verified after capture.

The [calibration](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_calibration.json) recorded 209 records
without loss. Both IRQ lines agreed on the first and terminal ticks for all
19 jobs. The 15 short jobs bounded the clock at 23.989447–24.011267 MHz.
All four checks per gap were consistent with continuous ticks: zero extra
32-bit periods during suspend and one during the active gap. The median
paired change in blocking time with recording enabled was −0.125 µs
(rounds ranged from −7.542 to +5.416 µs). Five rounds show no consistent
direction for this effect.

The [attribution capture](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_attribution.json) recorded 176
records without loss and both lines agreed for all 16 jobs. Shape setup
took up to 430 ms, longer than a 32-bit period at the conservative 10 GHz
ceiling. Assuming a stable clock, the first four 64 MiB jobs bound its
upper rate to 24.005655 MHz (rounded up). Rechecking all 16 jobs with
that ceiling gives 24.000476–24.000618 MHz relative to host time, within
the calibration interval but slightly above nominal 24 MHz.

| MiB | Capped ticks, two calls | Uncapped ticks, two calls |
| ---: | ---: | ---: |
| 64 | 37076, 36884 | 37067, 37063 |
| 68 | 40506, 40473 | 64876, 65204 |
| 72 | 43101, 42821 | 98758, 98030 |

Each entry sums first-to-terminal TM spans across the call's tiles,
excluding time between submissions. The slowdown above 64 MiB appears
inside these spans. No validated independent DMA, compute or stall counter
source brackets these Linux jobs, so the cause is not attributed.

Across all 50 archived physical jobs (15 trial, 19 calibration and 16 matched
attribution), every job produced the same literal per-line event sequence.
Line 0 recorded `0x03400000`, `0x01400003`, `0x05400003`; line 1 recorded
`0x03400000`, `0x01400003`, `0x03400003`, `0x05400000`, `0x05400003`.
Global drain order interleaved differently between lines, while per-line
order and multiplicity were unchanged across recording phases, idle gaps,
shape setup, matched runtime rewrites and cliff sizes. The first and terminal
codes are the ones used for span bounds. Local sources establish only the
terminal match: `ane_tm.c` waits for `0x05000000 | (nid << 16) | (td_count - 1)`,
so bits 16–23 are the NID and the low 16 bits are the last task index, giving
`0x05400003` for these four-task jobs. Types 1 and 3 have no local
documentation. The intermediate codes remain undecoded: this observes drained
records, not hardware issue order, event semantics or a DMA, compute or stall
counter measurement. The analysis reports this literal distribution as
`event_lines`; the physical archive test pins it.

The analysis now also reports each consecutive drained interval
(`phases`) and each tile's last line-1 interval as `final_tick_span`. The
final interval is the dominant one in every attributed job: over 99% of the
first-to-terminal span for the 64–72 MiB tiles and over 90% for the 4–8 MiB
remainder tiles. The earlier intervals stay in the
tens of ticks: across the 16 attributed jobs, first-to-`0x01400003` had a
median of 28 ticks, `0x01400003`-to-`0x03400003` 208 and
`0x03400003`-to-`0x05400000` 0 (maximum 4). Cost per MiB of the final
interval is flat below the cap and rises above it:

| Tile MiB | Final interval, ticks per MiB |
| ---: | ---: |
| 4, 8 | 602–626 |
| 64 | 573–590 |
| 68 | 951–956 |
| 72 | 1359–1369 |

At 64 MiB the final interval is about 1.5 ms; a single 68 MiB tile takes
about 2.7 ms and a single 72 MiB tile about 4.1 ms. This localizes the
slowdown to the interval after `0x05400000` and shows it is strongly
nonlinear in weight bytes above 64 MiB, consistent with the split
measurements. It does not identify the hardware mechanism.

The commands below run in the external `silicon/` tree with its own
`.venv`; neither is part of this repository:

```sh
.venv/bin/python -m silicon.tm_calibrate analyze-calibration silicon/m1_tm_calibration.json
.venv/bin/python -m silicon.tm_calibrate analyze-attribution silicon/m1_tm_attribution.json
```

### Controlled weight-cliff experiments

The matched comparison already shows that the maximum single weight buffer,
not total bytes, dominates: at 72 MiB the capped runtime's 64 + 8 MiB tiles
took about 1.76 ms of final-interval time on device while one 72 MiB tile took
about 4.09 ms. The weight-split archives agree on a knee: whole-call cost per
MiB rises from about 80 below 64 MiB to 344–394 above it (4.3–4.9×), while
split-call cost stays at 52–113 µs/MiB. Interpolating the whole/split ratio
crossing gives about 64.8 MiB at K = 4096 and 62.7 MiB at K = 3072; the latter
is not a pure capacity estimate because split cost also depends on shape.
Within a capped call, driver wait times add across tiles: the 64 MiB tile
reproduces an independent 64 MiB call within 2 µs, and the second tile's
blocking time accounts for only 43–56% of the marginal cost over that call
(about 0.21 ms is host overhead). The following experiments separate the
remaining hypotheses. They use only the existing runtimes, driver and TM
records, and should be frozen here before any physical capture.

A host-timed split-composition capture now exists
([`silicon/m1_weight_composition.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_weight_composition.json),
uncapped runtime, eight repeats, bit-exact outputs, no TM telemetry). At 72 MiB
of weights, one call took a median 4.50 ms; 64+8 took 2.66 ms, 36+36 2.63 ms
and 4×18 2.83 ms. Below-cap tiles cost 35–50 µs/MiB, with the smallest tiles
least efficient, so the split total is roughly linear in bytes plus per-call
overhead, not equal to the single-call time. Reusing one prepared 32 MiB buffer
took a median 1.06 ms per call versus 1.17 ms when alternating two identical
buffers; all eight paired rounds showed the alternating schedule slower
(ratio 1.06–1.34, median 1.10), which points to per-buffer residency rather
than capacity alone. These are host timings, not TM final-interval ticks, and
the split configurations are separate prepared calls rather than a capped
build.

The equal-byte factorization capture
([`silicon/m1_weight_factorization.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_weight_factorization.json))
adds two executed-geometry limits: K above 4096 is split into 4096-wide
chunks (4096×8192 ran as two 32 MiB tiles), and N above 16384 is split into
16384-column tiles (18432×2048 ran as 64+8 MiB). At 64 MiB the three
factorizations took 2.36, 2.56 and 2.59 ms, a spread smaller than the
within-shape min/max band, so geometry is not resolved there. At 72 MiB the
single 72 MiB tile took 5.41 ms while the automatically split 64+8 MiB form
took 3.62 ms, consistent with per-tile capacity but confounded by the runtime's
own split. Equal logical bytes do not imply equal executed geometry.

The fine host-timed sweep
([`silicon/m1_weight_sweep.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_weight_sweep.json), four
rotated blocks, 64 samples per shape) locates the knee at 64 MiB: segment
slopes are 3.7, 14.1 and 72.3 µs/MiB from 60 to 64 MiB, then 316, 262 and
315 µs/MiB from 64 to 68. The 64 MiB median (2.06 ms) agrees with the
independent matched-cliff archive (2.06 ms). This is the host-timed analogue
of E1 and supports H1 over H2, H3 and H4. The TM sweep below confirmed
the knee location with misses on magnitude.

A second sweep at K = 3072
([`silicon/m1_weight_sweep_3072.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_weight_sweep_3072.json))
shows the same knee: slopes are at most 41 µs/MiB up to 63.94 MiB and
122–419 µs/MiB after it. The exact 64 MiB point is unreachable at this K
because 64 MiB / (2 K) is not a multiple of 32, but the nearest points
(63.94 and 64.125 MiB) bracket it at 2.11 and 2.14 ms. The threshold follows
weight bytes, not the N/K factorization, as H1 predicts.

Input density at 72 MiB
([`silicon/m1_input_density.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_input_density.json)) shows no
zero-row skipping: a dense 32-row input took a median 4.73 ms and a
single-active-row input 4.77 ms (ratio 0.992, inside the ±3% band). The
projection is dominated by weight handling, not by the number of active input
rows, so H3 with row skipping is rejected at this granularity. The TM-based
E3 below gave a ratio of 0.996.

Hypotheses:

- **H1 capacity threshold:** per-engine weight storage saturates at 64 MiB,
  so cost per MiB is flat to 64 MiB and rises above it.
- **H2 transfer bandwidth:** time scales with total weight bytes regardless
  of tiling or geometry.
- **H3 compute:** time scales with multiply-accumulate count. Dense shapes
  make weight bytes and MACs collinear, so a null result cannot separate
  this from H2.
- **H4 geometry:** bank, stride or address conflicts make cost depend on the
  factorization of the same byte count, not only its size.

**E1, fine sweep around the knee (uncapped runtime, K = 4096, N a multiple
of 32):** 60, 62, 63, 64, 65, 66 and 68 MiB (`N = 7680, 7936, 8064, 8192,
8320, 8448, 8704`), two repeats each, alternating 64 MiB with each other
shape in one session. Primary measure: final-interval ticks per MiB.

- H1 predicts a flat slope through 64 and at least 1.25× the 63–64 mean at
  65 MiB.
- H4 predicts a gradual rise: 63 MiB already above 1.1× the 60 MiB slope.
- H2 and H3 predict a constant slope across the range.

Repeat the sweep at K = 3072 around 60, 62, 64, 66 and 72 MiB. H1 predicts
the knee in weight bytes is K-independent; a shifted knee points to geometry
(H4) or to K-dependent split efficiency.

Ring budget: one module load records at most 23 measured submissions. On the
uncapped runtime the K = 4096 list above at two repeats is 14 and fits, the
K = 3072 list is 10, E2 is 14 (two of its shapes are split by the runtime),
E3 is 16 and E5 is 16. A fully interleaved
E1 schedule (64 MiB alternating with every other shape, two repeats) is 24
and must be split across two module loads; E4 at 16 repeats per mode is 32
and needs the same treatment. Interleaving is implemented (`--interleaved`).
A two-repeat interleaved session is split across two module loads of four
shapes each (12 measured submissions per load); both repeats are archived.

First physical E1 result
([`silicon/m1_tm_sweep.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_sweep.json)): 14 jobs, no
stale records, both IRQ lines agreeing, clock 24.0001 MHz. Final-interval cost
per MiB was 583, 580, 585 and 576 at 60, 62, 63 and 64 MiB, then 664 at 65,
769 at 66 and 994 at 68. The knee location is 64 MiB and the slope above it is
not constant, so H2/H3 are rejected; H4 is not supported because 63 MiB is not
elevated. H1's sharp-threshold shape is supported, but its 65 MiB magnitude is
not: 664 is 1.14× the 63–64 mean, below the frozen 1.25×. The 64 MiB frozen
range holds; the 68 MiB value (67,560 ticks) is 4% above the frozen
64,656–64,980 range and is reported as outside rather than widened. Both
68 MiB repeats (65,312 and 69,809 ticks) lie above that range, so this is a
consistent session shift, not one outlier.

Interleaved E1 (`m1_tm_sweep_interleaved.json`, one repeat alternating 64 MiB
with every other shape) recorded 12 jobs with no stale records and both lines
agreeing. Cost per MiB is 575-577 through 64 MiB, then 663 at 65, 757 at 66 and
946 at 68. The 64 MiB frozen range holds; the 68 MiB point is now just below it
(946 vs 951-956) rather than above it as in the sequential capture, so the
68 MiB discrepancy is session-dependent and remains reported as outside the
frozen range, not widened.

The second interleaved repeat ran in two module loads of four shapes each
([`m1_tm_sweep_interleaved_r2_a.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_sweep_interleaved_r2_a.json),
[`m1_tm_sweep_interleaved_r2_b.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_tm_sweep_interleaved_r2_b.json);
12 measured submissions per load) and agrees with the first at every size.
Median final-interval ticks differ by at most 1.0%: 0.58, 0.36, 0.15, 0.13,
0.66, 0.19 and 0.98% at 60, 62, 63, 64, 65, 66 and 68 MiB. The 64 MiB reference
appears in both halves and differs by 0.14% between them. Cost per MiB is
575.9-578.8 through 64 MiB, then 667 at 65, 758 at 66 and 955 at 68. The 64 MiB
frozen range holds in both halves. The 68 MiB median (64,956.5) is inside its
frozen range this time, so the repeats straddle that range (the sequential
capture and first repeat sit above or below it, the second repeat inside) and
it is not widened. At 65 MiB the repeat is 1.18x the 64 MiB mean, still short
of H1's frozen 1.25x.

Five follow-up TM captures tested the host-timed results:

- **K = 3072 sweep** (`m1_tm_sweep_3072.json`): 10 jobs. Cost per MiB is
  575.7, 574.5 and 580.2 at 60, 62.06 and 63.94 MiB, then 714 at 66 and 1198.8
  at 72. The knee is again at 64 MiB.
- **Equal-byte factorizations** (`m1_tm_factorization.json`): 14 jobs. The
  three 64 MiB forms are 578.5, 588.2 and 601.0 ticks/MiB (spread 4%), so
  geometry is not resolved there. At 72 MiB, one 72 MiB tile is 1368.6 while
  the runtime-split 64+8 MiB form is 616.0, 2.2× cheaper. Both frozen
  predictions (64 and 72 MiB) held.
- **Input density** (`m1_tm_density.json`): 16 jobs, dense/single-row ratio
  0.996, inside the ±3% band and matching the host-timed 0.992. There is no
  zero-row skipping in either measurement.
- **Buffer reuse** (`m1_tm_reuse.json`): 22 jobs. Final-interval medians are
  18,516 ticks for one prepared buffer and 18,472 when alternating two
  identical buffers (ratio 0.996; paired ratios 0.981–1.009). The host-timed
  1.10× alternating penalty does not appear in the on-device final interval.
- **Split composition** (`m1_tm_composition.json`): 18 jobs. One 72 MiB tile
  took 98,062 ticks; 64+8 took 42,147, 36+36 43,244 and 4×18 42,755
  (0.430–0.441 of whole). The three split totals agree within 2.6%, and
  64+8 equals its independently timed parts (37,370 + 4,776 = 42,146). This
  supports additive per-tile cost (H1) over time following total bytes (H2).

**E2, factorization at fixed bytes:** 64 MiB as (8192, 4096),
(16384, 2048) and (4096, 8192); 72 MiB as (9216, 4096) and (18432, 2048),
uncapped. Two repeats, alternating with the 64 MiB reference.

- H1 and H2 predict all factorizations equal within noise.
- H4 predicts differences correlated with pitch modulo bank geometry.

**E3, input density at fixed weights:** 72 MiB uncapped with all-ones input
versus one active input row, eight repeats each, alternating.

- H2 predicts a ratio of 1.00 ± 0.03.
- H3 with zero skipping predicts a ratio near the active fraction; H3
  without skipping predicts no change, so a null does not separate them.

**E4, buffer reuse:** one prepared call repeated 16 times versus alternating
two prepared calls of identical shape and geometry.

- H1 and H2 predict alternating and repeated medians equal within noise.
- A slower alternating median indicates per-buffer residency, not capacity.

**E5, split composition at fixed total (needs a runtime build):** 72 MiB as
64 + 8 (existing), 36 + 36 and 4 × 18. H1 predicts every split total close to
the sum of the linear per-tile costs; H2 predicts all equal to the single-tile
time. The 36 MiB cap requires a FreeANE build that is not present locally;
the implemented capture runs separate prepared calls instead, so dispatch
overhead is part of each split total.

Frozen predictions from the existing archives, in final-interval ticks at
24 MHz: 4 MiB 2,492–2,505; 8 MiB 4,817–4,836; 64 MiB 36,672–37,777; 68 MiB
64,656–64,980; 72 MiB 97,814–98,546. Under H1, E1's 65 MiB prediction is
about 1.8–2.0 ms; under H4 it is about 1.6 ms. These are predictions, not
measurements, and must be checked against the capture rather than fitted
after it.

Procedure: run each experiment in one privileged session with the telemetry
module (`c1af35e`) and the same library hashes; verify every output; reject a
run on lost records, disagreeing IRQ lines, or clock bounds outside the
calibrated interval. Record the archive and compare against this frozen list
before any new hypothesis is added. Evidence from this remains measured
timing only; attributing the mechanism still needs an independent counter
source.

For the counter half of the holdout, use the [T8103 decode](https://github.com/allbilly/ane_driver/blob/main/docs/freeane-driver-scope.md#t8103-restore-analysis):

- Apple's `ANEPerfRequest` path identifies ten descriptors; its kernel has
  no mask-to-ID mapping. This is decode evidence, not a Linux API. Prefer a
  supported Linux source. Any new MMIO requires offline validation of the
  access sequence, power state and predicted behavior before a hardware test.
- The macOS client reports cumulative values. Establish Linux read semantics
  independently. If repeated reads are verified safe, compare two reads with
  no intervening work against frozen predictions for clearing and persistent
  counters. Two zeroes are inconclusive. Account for Apple's 16 reads of each
  address before comparing scales.
- For cumulative counters, compute adjacent differences per submission and
  reject negative deltas or ambiguous wraps.
- macOS DMA values are 64-byte beats on M1. Calibrate the Linux unit independently
  with two byte sizes before comparing volumes.
- `NE_COMPUTE_CYCLES` was unusable on macOS (CV 0.59–1.04, Spearman 0.37 with
  host duration versus 0.73 for DMA). Do not gate T6 on it without scaling
  controls.

E1 is wired to `SWEEP_SHAPES` on the uncapped runtime only and can be captured
and analyzed as (again, in the external `silicon/` tree, not this repo):

```sh
.venv/bin/python -m silicon.tm_calibrate capture-sweep > sweep.json
.venv/bin/python -m silicon.tm_calibrate analyze-sweep sweep.json
```

The privileged wrapper `silicon/t6_sweep.sh` loads the reviewed telemetry
module, runs the capture and restores the baseline on exit. It also accepts
shape overrides and the E3 density mode:

```sh
bash silicon/t6_sweep.sh
bash silicon/t6_sweep.sh --shapes 10240x3072,10592x3072,10912x3072,11264x3072,12288x3072 --repeats 2
bash silicon/t6_sweep.sh --interleaved --repeats 1
bash silicon/t6_sweep.sh --density
```

The telemetry ring holds 256 records and is not cleared by reading it. One
measured submission records 11 records (three markers and the literal event
lines), so one module load holds at most 23 measured submissions. Warmups are
unrecorded. E1 as listed is 14 submissions and fits; the fully interleaved
two-repeat schedule described above is 24 and was split across two module
loads of four shapes each, each including the 64 MiB reference; both halves
are archived. `capture-attribution` refuses a
plan over the budget before touching the device, and `analyze-attribution`
excludes warmups from the recorded job count.

`analyze-sweep` validates the recorded shape list, repeats and library hashes
instead of pinning the original three-shape matrix; `analyze-attribution`
still rejects a sweep archive. It also reports a per-shape median of final
ticks and ticks per MiB, and checks the frozen 64-72 MiB ranges only on the
exact shapes they were recorded on. E2 uses the same capture path with
`SWEEP_SHAPES` edited to the listed shapes. `validate_plan` derives the capped
tile width from `64 MiB / (2 K)`, so K = 3072 and K = 2048 plans are checked
against the cap they actually use. The real capped runtime confirms this
([`silicon/m1_cap_geometry.json`](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_cap_geometry.json)): at
K = 3072 it plans 10912+352 and 10912+1376 columns (63.94 MiB tiles) instead
of 8192+columns, while K = 4096 plans 8192+512. E3 is wired to
`capture-density` and
`analyze-density`, which report the dense/single-row median ratio and whether
it stays in the ±3% bandwidth band. E4 and E5 are wired to
`capture-reuse`/`capture-composition` (and `--reuse`/`--composition` in the
wrapper): E4 records 11 repeats of each buffer schedule and E5 two repeats of
the four split configurations, both within the 23-submission ring. E5 uses
separate prepared calls rather than a capped build, so dispatch overhead is
included in its totals.

### Counter measurement matrix

Proposed controls (not yet run): B = 64 MiB padded weights, W = 72 MiB,
S = 64+8 split, C = 64 MiB at 36 rows (same logical MACs and output count
as W, 12.5% more input bytes), F = 72 MiB reshaped to the same bytes and MACs
as W, D = 72 MiB with one active row. Except for C's row count and F's
K = 3072, these are 32-row FP16 projections at K = 4096. The [v1 plan](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/t6_controls.py)
excludes C from matched execution because it takes two row batches. Keep
the original C predictions below as untestable under that execution plan.
Predictions are relative to the measured 4.09 ms (W) and 1.76 ms
(S) final-interval totals and the 80 → 344–394 µs/MiB whole-call rise.

| Descriptors | Hypothesis | Frozen prediction | Needs interval? | Cannot support |
|---|---|---|---|---|
| nominal, throttle | clock/rate vs longer run | nominal(W)/nominal(B) near the time ratio if the rate held; a rate drop must appear as throttle growth | aggregate totals, interval to place it | Hz, or which block throttled |
| compute | compute work | compute(C) ≈ compute(W) if MAC-proportional; a value tracking time instead points to stalls | aggregate; interval for busy time | MAC utilization |
| input stall | weight starvation | ≥ B per MiB if weights starve the array; flat rejects a weight-side signature | sync to final interval | the missing resource |
| kernel stall | tile dependency, reload, banks | ≥ B per MiB if dominant; flat rejects | sync, per tile ideally | stall reason |
| output stall | writeback pressure (control) | output(W)/output(B) ≈ 1.125 from output elements | aggregate | proves little if flat |
| L2 throttle | L2 capacity, thrash or bandwidth | grows with the weight footprint; L2(C) ≈ L2(B) supports footprint (C keeps 64 MiB of weights but has W's MACs), L2(C) ≈ L2(W) supports MACs | sync for overlap | capacity vs bandwidth vs banks |
| DMA read, read/write | re-fetch vs proportional streaming | proportional: read(W)/read(B) ≈ 1.125; re-fetch: a larger multiple; read(S) ≈ read(B)+read(8) if recovery is per tile | aggregate per tile | overlap, memory tier, or that bytes are weights |
| DPE energy | real extra work vs waiting | grows with re-fetch or MACs; flat while time rises indicates waiting | aggregate; sync for average power | power of a specific unit |

These counters cannot by themselves prove DMA/compute overlap, bank
conflicts or a stall reason. That is why the evidence table in
[asahi-run.md](https://github.com/allbilly/ane_driver/blob/main/asahi-run.md#3-join-and-calibrate) requires synchronized
busy intervals or dependency traces for those claims.

Minimal closing experiment if the counters behave ideally: one module load,
per-tile bracketed reads joined to TM events, alternating B, W, S, C and F
with bit-exact outputs, both IRQ lines and zero loss. First establish
semantics with two reads and no intervening work (equal values if persistent,
zero on the second if clearing; two zeros are inconclusive) and two known byte sizes for the
DMA unit. If excess DMA appears at W and vanishes on S within the frozen
bounds, report the extra traffic. Attributing it to weight re-fetch also
requires controls that isolate weight traffic from other reads and show
that the event explains both timing changes on holdouts. H1 versus H4 (both
can re-fetch), DRAM versus L2, the exact stall reason and generality beyond
K = 4096 stay open without a verified bank map or dependency trace.

## Batch E attribution pending calibration

The [v1 supplemental plan](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/t6_controls.py) is included in Batch E
as `weight_controls`, independently of the original DMA/banking/tile digest.
SHA-256 `c31ac5de1466b4bb24213e7146d49b6853d6e37fe0882725e8ff02209314d6e5`.
Reproduce with `python3 -m silicon.t6_controls --fixtures discovery` or
`--fixtures holdout`. This generates CPU fixtures only. Below, dimensions are
`M × N × K`. Use actual padded bytes and submission counts.

| Case | Dimensions | Check |
|---|---|---|
| B | 32 × 8192 × 4096 | 64 MiB baseline |
| T | 32 × 1024 × 4096 | Isolated 8 MiB tail |
| W | 32 × 9216 × 4096 | 72 MiB whole, one submission |
| S | W split at column 8192 | Two submissions, identical output to W; retain both IDs |
| C | 36 × 8192 × 4096 | Same logical MACs and output count as W; rejected as an executed-work match |
| F | 32 × 12288 × 3072 | Same weight bytes and MACs as W; different geometry and activation traffic |
| L, H | 32 × {8064,8320} × 4096 | 63 and 65 MiB slices bracketing B |
| D | Same as W | Single active row; density only |

The pinned FreeANE `2fb6952:src/freeane.cpp:181–222` loops over 32-row
batches, padding inputs and issuing a submission for each. C therefore
executes batches of 32 and 4 valid rows. Confirm both IDs; exclude C from
matched execution comparisons. B, T, W and S share inputs, sliced weights
and reference outputs. The plan pins SHA-256 hashes for both fixture sets.

Use one archive per family. Run B,L,H,W,S,T,C,F,D then reverse, one
unrecorded warmup per call, 22 measured jobs per family. Reject overhead
above 5% in either paired host or B–F duration medians. The new DMA
diagnostic uses an absolute 1 MiB tolerance **after** independent
calibration and subtraction of non-weight traffic. Require L and B within
tolerance, H and W above it, and recovery within tolerance for S, S−B−T
and both corresponding split tiles. Score each round separately. A miss
stays a miss; this diagnostic cannot override the earlier predictions.
Both proposed limits are prospective experiment choices. They have no
physical validation yet. The standard Cartesian TM runner remains unsuitable
for live Batch E. The [offline adapter](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/t6_batch_e.py) uses
separate capture, manifest and archive schemas:

1. `calls(family, plans)` accepts `plan_info` snapshots keyed by case and
   produces 18 ordered call specs. Store each as `{'spec': spec}` in
   `capture['cases']`. S uses two tiles; C repeats tile zero for rows 0–31
   and 32–35. These identities come from the reviewed schedule, not TM fields.
2. `manifest(capture, module_sha256)` builds a review candidate. Supply an
   independently reviewed copy to `preflight()` with both starting dumps.
   It checks the frozen fixtures, runtime hashes, plans and room for 22 jobs.
3. `analyze(archive, reviewed, module_sha256, receipt_sha256)` requires the
   independent receipt, both raw rings, per-call output hashes, profiles and
   44 jobs in the stats delta including warmups. It returns raw paired samples
   with `calibrated=False`. Never substitute `delta` for corrected bytes.

Offline example: `python3 -m pytest -q oracle/test_tm_calibrate.py -k batch_e`.

Add `--schedule` to the fixture command to export the expected submission
identities. `score_family()` checks those identities, increasing job IDs,
whole-call output hashes and both rounds of corrected read bytes. It assumes
an independent join to verified raw captures and calibration. Its result
alone cannot establish attribution or detect omitted unrelated jobs.


- Compute per-call counts from validated tile intervals. Compare W with B
  and S with B + T. For once-through weights alone, both W and S represent
  72 MiB. Account for duplicated activations and per-submission traffic before
  attributing a difference to re-fetch.
- If traffic scales normally, test L2 throttle, input stall, kernel stall and
  throttle against work and time separately. Use C and F to challenge the
  footprint interpretation. A whole-submission snapshot cannot locate an
  event in the final TM interval.
- Require an event to predict **both** onset and split recovery on withheld
  cases within the frozen bounds. If multiple explanations survive, report
  the ambiguity. DMA overlap requires synchronized busy intervals, banking
  requires a verified bank map and conflict event, and a tile dependency
  requires a dependency trace. Keep T6 open if required evidence is absent.

### Holdout evaluation

Separate discovery and holdout input families. **Before viewing holdouts**,
freeze event predictions, numerical bounds, rejection rules and the expected
change for both onset and recovery. Use the [60–72 MiB and split controls](#controlled-weight-cliff-experiments)
only once the selected telemetry is available.

Archive raw events, submission IDs, tile extents, counter deltas, final TM
intervals and build identities. Require bit-exact outputs, matching IRQ lines,
valid clock bounds and zero lost records. Report misses without widening
bounds. Keep [T6](#remaining-work) open unless one event
explains both the slowdown above 64 MiB and recovery after splitting.
