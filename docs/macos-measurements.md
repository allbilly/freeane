# macOS M1 measurement archive

> Historical research from [Apple-Neural-Engine at 6d48f12](https://github.com/allbilly/Apple-Neural-Engine/tree/6d48f120991948efb56ef4ba4cccbc4746bafed8).
> Relative tool paths and commands assume that checkout unless stated otherwise.
> Hardware procedures require fresh review and approval. Never repeat either one-shot probe.


For remaining work see the [Mac runbook](https://github.com/allbilly/ane_driver/blob/main/mac-run.md) and
[Asahi runbook](https://github.com/allbilly/ane_driver/blob/main/asahi-run.md). This archive preserves the original predictions,
misses and reproduction commands. [Hosted compiler results](https://github.com/allbilly/Apple-Neural-Engine/blob/main/docs/freeane.md#h13-debug-records)
are separate from physical measurements.

## Runtime and counters (macOS on the physical M1)

The service-compiled MIL path returns DMA counters. The paired experiment
below did not reproduce Linux timing. Continue [T6 on Linux](m1-weight-timing.md#remaining-work).

**Debug cache visibility.** `_ANEModel.cacheURLIdentifier` is
  `SHA-256(model path)_SHA-256(key)`; the in-memory descriptor's
  `hexStringIdentifier` is `SHA-256(MIL)_weightsHash_SHA256(options plist)`.
  Neither includes the debug flag or stats mask, while the compiler service's
  content key includes both. Compiled artifacts and `equivalence.plist` live
  only under the EPERM-protected `/Library/Caches/com.apple.aned[/26C62]`,
  `aned` logs redact the identifier, and no readable file carrying it exists.
  Service debug and non-debug MULs were both 65,536 bytes with identical
  mask-2/mask-15 DMA deltas, so no debug-section association can be
  established from the client side; only the opaque identifier is exposed.
  Stats-buffer sizing is the `__debug_info` byte length, not a mask
  ([descriptor decode](https://github.com/allbilly/ane_driver/blob/main/docs/freeane-driver-scope.md#t6-telemetry-only)).

### Paired capture predictions

Frozen predictions for the first paired run: use 8 rotated rounds per mask
after 4 warmups. Compare median host ns/MiB at 72 versus 64 (predict ≥1.5×)
and each split total versus 72 (predict ≤0.75×), separately for masks 0 and
2. Predict mask overhead within ±10% at 64. For 32 rows expect the exact
DMA formula below. For 16 rows halve input and output traffic only.
Bracket width-128 MUL with width-64 MUL: expect 8/12 then 4/6 on adjacent
reads if shared, and 4/6 after 20 ms idle. Reject contaminated differences.
For a compute proxy predict 16-row 64 MiB / 32-row 64 MiB = 0.5 ±0.1
and 16-row 64 MiB / 32-row 32 MiB = 1 ±0.2. Reject idle sensitivity
above 20% versus back-to-back MUL medians. These are macOS controls only.

### Paired results

[Raw paired archive](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_paired.json), M1, macOS 27.3 (26C62).
`silicon.h13_paired` generates `weight_split.vectors(n, 4096)` for each
whole shape, casts the 0/1 inputs to FP16 and slices the same weights and
CPU outputs across splits. The plan includes SHA-256 hashes. The runner
preloaded 18 service models per mask and verified all 464 output slices
bit-for-bit outside timed intervals. Host times span the first synchronous
call through the final return, including dispatch gaps for splits. Each
mask ran in a separate process, mask 0 first. No TM times are inferred.

| Median host ms | 64 | 72 | 64+8 | 36+36 | 4×18 | 72/64 cost per MiB |
|---|---:|---:|---:|---:|---:|---:|
| Mask 0 | 1.970 | 2.199 | 2.467 | 2.320 | 2.792 | 0.992 |
| Mask 2 | 1.942 | 2.146 | 3.352 | 2.876 | 4.720 | 0.982 |

Both slope predictions and all six split predictions missed. Mask 2 was
1.4% faster at 64, inside the overhead band; fixed mask order limits causal
interpretation. Every one of 231 adjacent counter differences matched the
expected DMA quantities, including interleaved models and idle gaps. Read
these as a shared sequence across requests in this process. No cross-process
isolation was established.

`NE_COMPUTE_CYCLES` ratios were 1.61 at half the rows and 1.36 at equal
MACs: both missed. Idle versus adjacent MUL medians changed by +15% for
compute, +90% for nominal, +144% for kernel stall and +115% for NE throttle.
Reject the latter three as isolated workload measures. Other labels lack
independent stall calibration. The service attributes exposed live I/O and
procedure metadata only. A separate Instruments replay exited successfully
with 232 main-thread start/end pairs each for 6/27 codes 104 and 105 and
36 ANE compile/load intervals. None establishes internal weight extents.
Do not apply these timings or event ratios to Linux submissions.

Reproduce after building `build/h13_counters` below, using a fresh directory:

```sh
build/ct/bin/python -m silicon.h13_paired build/h13_counters build/paired
```

The directory contains the call plan, full reports, `archive.json` and
`summary.json`. Use `--analyze` on that directory to reprocess without
submitting jobs. The earlier calibration below used a different seed and
checked only the last output per component.

### T6 counter results (M1, macOS 27.3, 26C62)

Use normal MIL compile/load through `_ANEClient` (key `net`, QoS 25).
In two fresh width-64 MUL series, `aned` logged `ThirdPartyAppUsingANE
StatsMask=0` at entry and the client getter stayed zero. The later
`ANEF Perf Stats mask` matched the request; both program creation
`statsMask` and `Stats mask value` followed the driver column below.
The second series added `CompileANEProgramForDebugging=YES` to client
options. Both series loaded and ran, with identical 65,536-byte model sizes.
`net_options.plist` trials with flat, `CompilerOptions` and `Flags` dictionaries
also gave 65,536 bytes. `cacheURLIdentifier` is
`SHA-256(model path)_SHA-256(key)`, `modelURL` referred to the MIL input
directory and `sourceURL` was nil. That identity ignores the debug flag, and
debug and non-debug service MULs were indistinguishable (same size, same
mask-2/mask-15 DMA deltas), so nothing proves the service emitted a debug
section.
The standalone debug MUL had 2,576 debug bytes in an 81,920-byte image;
direct load failed at stage 4 (57, operation not permitted) even at mask 0.
Use only the service compile/cache path for runtime comparisons.

Pass `kANEFPerformanceStatsMask` at compile, load and evaluation. Wrap a
1 MiB IOSurface in `_ANEIOSurfaceObject`, then `_ANEPerformanceStatsIOSurface`
with `statType:0`, and pass it in the request's `perfStats` array. Read
`request.perfStats` after evaluation. An empty array gave no statistics
in the initial probe, which also omitted the evaluation mask.

| ANEF | Driver | `perfCounterData` bytes | `pStatsRawData` bytes |
|---:|---:|---:|---:|
| 0 | 0 | — | — |
| 1 | 1 | — | — |
| 2 | 4 | 232 | 0 |
| 4 | 8 | 232 | 560 |
| 8 | 2 | 0 | 560 |
| 15 | 15 | 232 | 560 |
| 16 | 0 | — | — |

Dash means no stats object. `hwExecutionTime` was zero whenever present.
`performanceCounters` supplied 24 names and `kANE_UKNOWN` for 232-byte
records. Mask 4 alone yielded zeros in the exploratory control. Use mask 2
and consecutive differences; absolute readings carry prior activity.
The cycle and stall labels still need independent calibration.

### Counter calibration prediction

Width-64 dense FP16 MUL gave successive mask-2 DMA deltas of 4 read
and 6 combined. If the unit is 64 bytes, widths 128, 256 and 1024 should
give exactly 8/12, 16/24 and 64/96. For a separate cached MIL projection
with 32 rows and K=4096, one weight pass predicts 16,384 read units per
logical MiB plus input traffic. Compare 60–72 MiB without assuming the
Core ML and FreeANE programs have the same physical layout.

### Calibration outcome

[Physical samples](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_counters.json): all predicted MUL pairs matched.
For **every one of 126 adjacent differences** across 14 separately evaluated
projection components, `kANE_DMA_READ_BYTES` was `16384 × MiB + 4096`;
`kANE_DMA_READWRITE_BYTES` added `128 × MiB`. Multiplying by 64 gives exactly
the FP16 weights plus a 256 KiB input, then the 32-row output. Thus the
observed unit is 64 bytes despite the labels. Each component's last output
matched the full CPU reference. This measures DMA volume; it cannot identify
the memory tier or physical tile boundaries. Split components ran separately.

The same archive shows `kANE_NE_COMPUTE_CYCLES` is unusable. It is cumulative
and monotone (no negative adjacent differences), so per-call deltas are
well-defined, but across 12 repeats per shape the coefficient of variation is
0.59–1.04 and the within-shape max/min ratio is 5–17×. Medians in Mcycles were
2.05 (32 MiB), 1.87 (60), 1.97 (63), 1.50 (64), 1.64 (65), 5.19 (68) and 3.65
(72): no monotonic trend with tile size, and 68 exceeds 72 although 72 MiB is
slower. Its Spearman correlation with host duration is 0.37, against 0.73 for
DMA, and the shape means overlap (64 MiB 2.65 ± 0.77, 68 4.88 ± 0.84, 72 4.08
± 1.05). The 64+8 split sums to about 4.44 against 4.08 for a single 72 MiB
tile, so it also fails to show the 2.32× split recovery seen in timing.
`kANE_DMA_READ_BYTES` in the same archive has zero within-shape spread, which
confirms the delta method and isolates the compute counter as the problem.
Do not use it for per-job attribution or aggregate shape comparison.

Reproduce with the environment below (Python 3.12 used here). Use a fresh
output directory. It retains all ten readings per model and mask.

```sh
xcrun clang -fobjc-arc -O2 -framework Foundation -framework IOSurface \
  silicon/h13_counters.m -o build/h13_counters
build/ct/bin/python -m silicon.h13_counters build/h13_counters build/t6
```

### Frozen IOReport experiment

Same weight-byte series as the TM sweep, measured on macOS with the ANE,
recording DRAM bytes, energy and clock residency:

| Size | Prediction to check |
|---|---|
| 60, 63, 64 MiB | flat bytes/MiB (H1) |
| 65, 68, 72 MiB | a slope rise if above-cap work re-reads weights (H1); flat if it is pure bandwidth (H2) |
| 64+8, 36+36, 4×18 MiB | split traffic close to the sum of parts under H1 |

Decision rules are in
[controlled weight-cliff experiments](m1-weight-timing.md#controlled-weight-cliff-experiments).
Record predictions before capturing; report misses, do not widen ranges.

### IOReport outcome

[Raw active/idle pairs and normalized results](https://github.com/allbilly/Apple-Neural-Engine/blob/main/silicon/m1_ioreport.json)
use `elapsed_ns` for the idle ratio; the hardware sampling window includes
additional sampler overhead. AMC ANE RD ranged from 1,055,121 to 1,055,928
B/MiB/repeat for singles and 1,061,111–1,073,069 for splits. The predicted
above-cap read increase missed. Flat traffic is compatible with H2 but
does not establish bandwidth as the cause. System F0 traffic was noisy;
some net writes were negative. ANE energy was 52 mJ for 72 versus 65, 62
and 82 mJ for the respective splits (32 calls, integer mJ resolution).
DCS_VMAX was active throughout each workload; DCS_VNOM and ANE_ADCLK_TRIG
were inactive. These states did not distinguish ANE clocks.

Separate native Core ML replay: all 14 `ios16.linear` plans preferred ANE.
Instruments (Core AI, Neural Engine and Core ML) showed a named cached ANE
load per component and 36 start/end pairs each for kdebug 6/27 codes 104
and 105 on the launched main thread per model (4 warmups + 32 predictions).
Load intervals are not inference durations. `aned` reported one model per
component, `modelSize = logical bytes + 49,152` and another 1 MiB wired.
This corroborates ANE placement on replay. No internal weight-buffer map
was exposed. The original capture flags remain false and attribution is rejected.

### Capture procedure (physical M1 only)

Use arm64 Python 3.12 with Xcode command-line tools. From the repo root:

```sh
mkdir -p build
python3.12 -m venv build/ct
build/ct/bin/pip install coremltools==9.0 numpy==1.26.4
xcrun clang -fobjc-arc -dynamiclib -framework Foundation -lIOReport \
  silicon/h13_ioreport.m -o build/h13_ioreport.dylib
build/ct/bin/python -m silicon.h13_ioreport build/h13_ioreport.dylib build/inventory
plutil -p build/inventory/channels.plist | grep -Ei 'ANE|neural|dram|dcs'
```

Check channel scope and units. System-wide DRAM traffic cannot by itself
establish ANE reads. If usable channels exist, close other ANE workloads:

```sh
build/ct/bin/python -m silicon.h13_ioreport build/h13_ioreport.dylib \
  build/m1-ioreport --capture
```

Use a fresh directory per trial. The sampler runs 32-row FP16 projections
with K=4096, 31 active inputs per row and shared dense ±1 weights. Each split
uses the same weight slices as the combined model. Four warmups precede 32
repetitions and a matched idle window. Inspect `runs.jsonl` and the active
and idle plist deltas. Verify placement with Instruments and check physical
tiling separately: `CPU_AND_NE` permits CPU fallback and Core ML may split
large weights. Reject attribution if either check fails. Normalize idle
traffic to active time before subtracting and dividing by repetitions and
logical MiB. Record raw measurements even when predictions miss.

[Static T8103 restore analysis](https://github.com/allbilly/ane_driver/blob/main/docs/freeane-driver-scope.md#t8103-restore-analysis)
uses macOS 26.6.2 (25G83); keep it separate from the physical 26C62 runs.
