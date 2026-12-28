# Base M1 accumulator and KernelDMA measurements

Tested on T8103 under Asahi Linux `7.1.13+`. These are two separate
experiments. The accumulator tests exercise the production linear schedule.
The DMA benchmark uses a separate, single-task matrix-vector schedule.

## Accumulator

We reproduced [Eileen Yoon's M1 result](https://eiln.github.io/posts/ane.html)
with 256 binary16 ones and a constant weight. Both the C++ oracle and
Verilator now match the M1 **before** host scaling and splitting.

| Weight | Exact dot | Raw M1 bits | Raw value | FreeANE FP32 result |
|---:|---:|---:|---:|---:|
| 127.9375 | 32752 | `77ff` | 32752 | 32752 |
| 128 | 32768 | `7c00` | +Inf | 32768 |
| −128 | −32768 | `f800` | −32768 | −32768 |
| −128.125 | −32800 | `fc00` | −Inf | −32800 |

With 128 weights of +256 followed by 128 of −256 the raw output is +Inf.
Reversing the order gives zero. The public paths yield zero in both orders.
Changing the second half to −128 yields raw +Inf and public 16384.
The observations distinguish product, accumulator and readout:

- A single product of −32768 gives −Inf, while two products of −16384
  sum to finite −32768. This is consistent with a signed Q16.16 running
  sum and a separate product overflow check.
- The finite sum 32752 + 8 rounds to 32768 at FP16 readout. The generic
  M2 converter and previous oracle clamped that rounded value to infinity.
  The M1 readout preserves finite exponent 30 and passes through the
  accumulator's sticky infinity states.

During preparation FreeANE measures the largest absolute row sum of W
and the corresponding maxima for the two K halves. If the full bound
reaches 32768 for unit activations and both half bounds are smaller,
the runtime makes two passes over the same packed weights, zeroing
the inactive activation interval each time. It reverses each pass's
power-of-two scaling and adds partials in FP32. For the +128 example
this gives 16384 + 16384. A concentrated single product cannot benefit
from splitting. All passes target a conservative magnitude of 32736,
leaving 32 units for activation conversion and arithmetic rounding.
Partial results still undergo FP16 rounding.

```sh
cmake -S . -B build/probes -DFREEANE_RAW_PROBES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/probes -j4
flock "$HOME/ane.lock" build/probes/test-accumulator
```

Run `test-accumulator` in the [ORACLE and RTL builds](simulation.md) as well.
Without `FREEANE_RAW_PROBES`, the test checks only the public API paths.

## Precision sweep

Run `test-precision` in each of the same three builds. The raw test crosses
all 31 finite FP16 exponent fields, both signs and fraction fields
0, 1, 511, 512 and 1023. That gives 310 × 310 one-term products, including
signed zero and subnormals. The independent reference decodes each operand
to double, applies the exponent gate, rounds to the 2⁻¹⁶ grid and models
FP16 readout. It does not call the C++ simulation.

| Raw observation | Products |
| --- | ---: |
| Exact, including zeros | 24,932 |
| Nonzero exact product became zero | 10,160 |
| Finite nonzero rounded result | 46,660 |
| Overflow to infinity | 14,348 |
| Mismatches against expected M1 bits | 0 |

The physical M1, ORACLE and RTL agreed. The product gate discards effective
exponent-field sums below 14 (subnormals use field 1). Surviving products
round to the fixed-point grid, with ties away from zero. The counts describe
this deliberately boundary-heavy sample, not an error rate for model weights.

The scaled test crosses the same 310 activations with 40 individual
power-of-two weights from 2⁻²⁴ through 2¹⁵. All 12,400 expected products
are exactly representable in FP32. Before the fix, 790 results differed
per input API. All now match on all three backends. Another 500 cases check
signed cancellation with a small residual, varying lane offset, operand
order and magnitude. These tests do not imply exact general dot products.

On Linux the packer lifts small weight rows by an exact power of two when
their absolute sum is below 1/1024 of the tile target (the maximum absolute
row sum clamped to [1, 16384]). The resulting sum stays within that target.
Each output channel reverses its own shift before K reduction. Raw probes
use the original weight bits. A single scale cannot preserve every term
when the elements within a row differ greatly in magnitude.

For FP32 activations the runtime retains the scaling exponent even when
the factor itself would underflow or overflow. When multiple K partials
are required and any nonzero input magnitude is below 2⁻¹⁰⁰ or at least
2⁸⁰, it uses a bounded FP64 host scratch stripe to avoid losing tiny
partials or overflowing before cancellation. The final output must still
fit FP32. The tests include opposite `2¹²⁷ × 16384` terms within one tile
and across K=4096, and reject a final sum outside the FP32 range.

## KernelDMA

The [M3 prefetch investigation](https://eiln.github.io/posts/ane-dma.html)
motivated this sweep. The usual FreeANE program streams the weight matrix
through **TileDMA**. Its four active coefficient channels read activation
scratch, each `32*K*2/4` bytes, at most 64 KiB. Sweeping the matrix size
there cannot test the proposed 1 MiB KernelDMA boundary.

[`bench-kernel-dma`](../scripts/kernel_dma.cpp) instead generates a 1×1
matvec using the H13 single-task register layout documented in
[`allbilly/ane`'s GEMM example](https://github.com/allbilly/ane/blob/ddead94/examples/gemm.py).
It checks the 16 enabled coefficient channels, offsets and buffer sizes
in the generated descriptor. The kernel payload starts at byte 640 in
the command BO. All channels use configuration `0x81`, 64-byte-aligned
equal slices of `2*N*K/16` bytes and binary16 weights of 0.5. K stays at
2048 throughout the sweep. Bit 27, labeled `PrefetchParticipateEn` in the
provisional H13 register map, is clear in `0x81`. This test does not establish
whether M3-style speculative prefetch is active. Each input is 1. Every output channel must be
1024 after each submission; buffers are poisoned before timing. The split
control partitions N across two separate weight BOs and concatenates the
output channels. Both alternatives read 16 MiB of weights at the 1 MiB
point and perform the same number of MACs.

```sh
cmake --build build/probes --target bench-kernel-dma -j4
for r in 1 2 3; do
    flock "$HOME/ane.lock" taskset -c 6 build/probes/bench-kernel-dma > "dma-$r.csv"
done
```

Three runs of 101 shuffled rounds after five warm-ups each. Table entries
are pooled medians. [Per-run percentiles and medians](results/m1-kernel-dma.csv).
Wall time covers blocking submission through completion, excluding buffer
preparation, output poisoning and checks. GB/s is total encoded weight
bytes divided by wall time. Thread CPU time measures caller work during
that interval; it does not isolate enqueue time or device cycles.

| KiB/engine × submissions | Wall µs | Thread µs | Effective GB/s |
|---:|---:|---:|---:|
| 256 | 119.79 | 45.75 | 35.01 |
| 512 | 214.55 | 73.62 | 39.10 |
| 960 | 378.97 | 122.12 | 41.50 |
| 1024 | 404.01 | 129.62 | 41.53 |
| 1088 | 426.01 | 135.71 | 41.84 |
| 1984 | 757.43 | 234.18 | 42.92 |
| 2048 | 782.18 | 241.27 | 42.90 |
| 2112 | 804.85 | 248.00 | 42.99 |
| 480 × 2 | 404.13 | 139.62 | 38.92 |
| 512 × 2 | 429.55 | 147.12 | 39.06 |
| 544 × 2 | 449.13 | 152.70 | 39.69 |

At 1024 KiB the split was slower in all 303 paired rounds. The median
extra wall time was 25.63 µs, comparable to the 25.38 and 23.25 µs at
the neighboring controls. This cost includes an extra dispatch, rereading
the input and any scheduling differences. A separate small 512×512 control
took 35.08 µs including its computation. The driver did not expose separate
enqueue and execution timestamps.

No M3-like discontinuity was observed at either boundary. No DMA workaround
is enabled. The host thread was pinned to CPU 6, with `schedutil` active.
The driver exposed neither ANE frequency control nor die temperature.
The battery hotspot sensor read 41.2 °C at the start of each run; it cannot
establish a constant die temperature. Randomized order limits drift, but
this is not a frequency-locked experiment or a conclusion about other DMA modes.

### Independent base M1 and M1 Max results

[ANEMLL’s cross-chip profile](https://gist.github.com/Anemll/39f657dc48b402747bdd96458edd415f/08bfe6e16cc41f5b9e8e161bcb7fffbfef8a3ee1)
also found no slowdown on base M1. With 16 cores and FP16 weights, ANEMLL
held `Cout=4096` and varied `Cin` from 2016 to 2048. FreeANE held `K=2048`
and varied `N` from 3840 to 4096 for the comparison below.

| Chip and test | KiB/core | Below boundary | At 1 MiB | Latency ratio (at / below) |
| --- | ---: | ---: | ---: | ---: |
| M1, ANEMLL (MacBookPro17,1) | 1008 → 1024 | 520 µs | 493 µs | 0.95× |
| M1, FreeANE (T8103) | 960 → 1024 | 378.97 µs | 404.01 µs | 1.07× |
| M1 Max, ANEMLL (MacBookPro18,2) | 1008 → 1024 | 458 µs | 1381 µs | 3.02× |

FreeANE’s latency rose in proportion to the 6.7% increase in weight bytes:
effective bandwidth held at 41.50–41.53 GB/s. ANEMLL used native macOS
`eval_us`; FreeANE measured blocking Linux submissions. Compare the change
within each row, since the timing intervals and control shapes differ.

The M1 Max result rules out generalizing the base M1 observation to the
whole family. Keep splitting disabled on base M1 and measure the encoded
transfer size and split cost on each new chip and DMA configuration before
enabling a workaround. These measurements do not establish why the chips differ.

### Dangerous multi-row KernelDMA tiling (`Width > 1`)

The 1-task 16-engine KernelDMA schedule (`h13g::kernel`, weights on BAR 3)
handles arbitrary `Width = 1` weight sizes (tested up to `8448×2048` / 2 MiB
per engine above and `16384×576` / 1.125 MiB per engine). However, when
`Width > 1` (multi-row prefill), the ANE caches coefficients across pixels and
**exceeding the per-engine coefficient budget hangs the hardware**:

- `N = 960, K = 576, W = 128` (`69.1 KiB/engine`, `1.05 MiB` total weights)
  returned `ETIMEDOUT` (`errno = 110`) and **wedged `/dev/accel/accel0`**
  until reboot/driver reload, even though `N = 960, K = 576, W = 1` passed
  with zero errors and `N = 576, K = 576, W = 512` (`40.5 KiB/engine`, 3×
  larger L2 footprint) passed with `0` mismatches (`287.7 µs`, `1,181 GFLOP/s`).
- `N = 128, K = 64, W = 64` (`1 KiB/engine`, `N > K`) passed with `0`
  mismatches, ruling out `N > K` as the cause.
- For `N > 512` (`e_ch > 32` channels per engine), hardware reads weights in
  32-channel-per-engine (`512`-column) blocks per engine (`[16, blk_groups, K, len]`).

**Safe production bounds enforced in `src/freeane.cpp` (`run_kdm_tile`):**
- Never submit a multi-row (`Width > 1`) KernelDMA slice exceeding
  `slice_e = max(1, min(32, 20480 / K))` (`<= 40 KiB/engine`), with an
  explicit verified whole-tile allowance only for `se == 32` and
  `e_ch * K * 2 <= 42000` (covering `576×576` at `40.5 KiB/engine`).
  The private Tiny Whisper window path also supports two balanced slices
  at K=384: N=1152 uses 36 channels/engine per slice (27 KiB), N=1536
  uses 48 (36 KiB). Each slice restarts the 32-channel packing groups.
  Both stay below the 40 KiB cap; the public matmul path is unchanged.
- Keep L2 working set `(K + slice_n) * l2_stride <= 2 MiB` and `Width <= 512`.
- Keep `M <= 32` on the 4-task TileDMA schedule (`h13g::linear`): KernelDMA's
  64-byte per-channel stride turns contiguous single-row reads into 8× more
  uncached DMA loads, hurting decode (`tg128`) if used for `M = 1`.
