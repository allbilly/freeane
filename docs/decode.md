# SmolLM2 decode on the base M1

See [M1 speculative decoding and transformer scheduling](m1-speculation.md)
for the paired greedy and prompt-lookup benchmark.

![M1 projection throughput and cost per token](decode-m1.png)

The Asahi runtime uses one four-task TileDMA submission per weight tile
through 32 rows. Previously it switched to KernelDMA at nine rows. At that
boundary the 49,152 × 576 vocabulary matrix went from three submissions
to 96, and the combined gate/up projection went from one to six. Larger
batches still use KernelDMA. The change leaves the one-row path alone.

## Projection replay

Median projection times summed across the model, in ms per batch. Each
column uses the same combined QKV shape to isolate the runtime change.

| Rows | GGML CPU | FreeANE before | FreeANE after |
| ---: | ---: | ---: | ---: |
| 1 | 9.16 | 11.36 | 11.28 |
| 2 | 13.65 | 11.47 | 11.43 |
| 4 | 23.09 | 11.56 | 11.76 |
| 8 | 42.33 | 11.87 | 12.01 |
| 9 | 46.18 | 20.81 | 12.07 |
| 16 | 80.16 | 21.10 | 12.62 |
| 32 | 159.99 | 25.58 | 13.89 |

[Before](results/decode-before.csv) and [after](results/decode-after.csv)
on Asahi Linux 7.3.8+, CPUs 4–7, `schedutil`, `poll_sleep_us=1`.
FreeANE base `76e1a34`, llama.cpp `2507b24f3`. Clocks were unpinned.
The two sweeps were sequential. Small differences below nine rows reflect
run variation. The maximum relative L2 error was 0.000295 or less.

The [replay](../scripts/decode.cpp) rotates 30 independently generated
FP16 matrices for each transformer projection, plus a single vocabulary
matrix for the head. Each shape has six trials alternating which device
starts. Each trial times four passes over the 30 matrices or three calls
for the vocabulary head. The four-thread GGML CPU graph and `freeane_run`
receive identical inputs. The latter calls prepared plans directly, avoiding
the adapter's snapshot comparison for mutable synthetic GGML weights.
Every plan is checked against CPU before timing. Arithmetic intensity
counts useful FLOP divided by logical bytes for FP16 weights, FP32 inputs
and FP32 outputs. The aggregate uses 30 × (QKV + O + gate/up + down) plus
one vocabulary projection. It excludes graph scheduling, attention, weight
preparation and sampling. Two simultaneous rows are distinct from two
successive dependent tokens.

Run from FreeANE after `bash scripts/ci_llamacpp.sh ~/llama.cpp --build-only`:

```sh
bin="$PWD/.ci/dl/bin"
c++ -O3 -std=c++17 -Iinclude -I"$HOME/llama.cpp/ggml/include" \
    scripts/decode.cpp .ci/build/libfreeane.a -L"$bin" -Wl,-rpath,"$bin" \
    -lggml-cpu -lggml -lggml-base -o .ci/decode
OMP_WAIT_POLICY=PASSIVE flock ~/ane.lock taskset -c 4-7 .ci/decode > .ci/results/decode.csv
uv run --no-project --with matplotlib==3.11.2 python scripts/plot_decode.py \
    docs/results/decode-before.csv .ci/results/decode.csv .ci/results/decode.png
```

## Single-token graph experiment

Tracing SmolLM2-135M-Instruct F16 showed five submissions per layer: Q,
combined KV, O, combined gate/up and down. The head uses three more.
The [optional llama.cpp patch](../scripts/llama-m1-decode.patch) expands
Q, K and V before RoPE so the existing adapter sees all three projections
in the same graph segment. The combined projection uses one submission,
reducing the count from 153 to 123 per token. The eight-token greedy
completion from `scripts/ci_hardware.py` matched CPU with both schedules.
Combining projections can change FP16 scaling, so agreement on one prompt
does not guarantee identical output on others.

Apply to a separate checkout of `allbilly/llama.cpp` at `2507b24f3`,
build its dynamic adapter, then compare the same executable with
`LLAMA_FREEANE_DECODE_QKV` unset and set to `1`. Any set value enables
the experiment on single-token Llama graphs with hidden width 576.

```sh
git -C "$LLAMA_CHECKOUT" apply "$PWD/scripts/llama-m1-decode.patch"
bash scripts/ci_llamacpp.sh "$LLAMA_CHECKOUT" --build-only
FREEANE_FORCE_MATMUL=1 LLAMA_FREEANE_DECODE_QKV=1 taskset -c 4-7 .ci/dl/bin/llama-bench \
    -m "$HOME/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf" \
    -dev FreeANE -ngl 99 -t 4 -fa 1 -p 0 -n 128 -r 1 -v
```

Five rounds alternated CPU/base/fused and fused/base/CPU. CPU ran with
the FreeANE plugin removed and `-dev none -ngl 0`. Values are tok/s.

| Mode | 1 | 2 | 3 | 4 | 5 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 101.23 | 126.51 | 115.92 | 133.06 | 102.47 | 115.92 |
| FreeANE | 54.19 | 42.91 | 69.26 | 66.61 | 66.61 | 66.61 |
| FreeANE combined QKV | 57.15 | 46.24 | 47.63 | 61.13 | 73.23 | 57.15 |

With `OMP_WAIT_POLICY=PASSIVE` and `-C f0 --cpu-strict 1` added to
the same command, FreeANE runs alternated base/fused then fused/base.
The CPU-only comparison ran separately with the same affinity settings.

| Mode | 1 | 2 | 3 | 4 | 5 | 6 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 105.04 | 106.88 | 106.91 | 104.46 | 101.20 | 94.90 | 104.75 |
| FreeANE | 58.63 | 59.47 | 59.07 | 57.57 | 58.11 | 59.42 | 58.85 |
| FreeANE combined QKV | 64.02 | 65.10 | 64.90 | 64.82 | 64.03 | 63.82 | 64.42 |

With fixed worker affinity the median increased 9.5% and all six pairs
favored QKV grouping. The first series had a wider spread and the opposite
median ordering. Keep this patch opt-in. CPU led in this earlier comparison.

## Concurrent CPU and ANE decode on the updated driver

[Eight alternating rounds](results/decode-split.json) on M1 Linux 7.3.8+,
SmolLM2-135M F16, `tg128`, cores 4–7, `reuse_bars=Y`, `poll_spin_us=0`,
`poll_sleep_us=1`, profiling disabled. Each sample records tok/s, device
submissions and split projections including warmup.

| Mode | Median tok/s | Device jobs | Split projections |
|---|---:|---:|---:|
| CPU, four threads | 108.20 | 0 | 0 |
| ANE projections, one host thread | 95.16 | 15,867 | 0 |
| Hybrid, one host thread plus three workers | 114.93 | 15,738 | 15,609 |

The hybrid mode (`LLAMA_FREEANE_SPLIT=auto`, called `auto` in the JSON)
uses FP32 NEON accumulation for a tail of F16 output rows while the ANE
computes the rest. It is separate from the default CPU scheduling policy.
All modes matched the eight-token greedy completion. CPU samples varied
from 83.78 to 115.22 tok/s; this result is specific to this host and model.
The hybrid result cannot be used to infer ANE-only bandwidth.

After the NEON tile and lock-free worker updates, [four alternating rounds](results/decode-split-tuned.json)
on the same host and driver measured:

| Mode | Median tok/s | Range | Device jobs | Split projections |
|---|---:|---:|---:|---:|
| CPU, four threads | 94.74 | 68.68–107.23 | 0 | 0 |
| ANE projections, one host thread | 90.87 | 90.20–91.88 | 15,867 | 0 |
| Hybrid, one host thread plus three workers | 140.07 | 138.71–140.86 | 3,999 | 3,999 |

Matched before/after comparisons measured 85.98 to 90.87 tok/s for pure ANE
1T QKV (+5.7%) and 99.15 to 140.07 tok/s for hybrid 1T QKV (+41.3%). The
CPU-only 4T reference was 94.74–108.32 tok/s across runs, so hybrid is about
1.30–1.48× CPU. Device jobs in hybrid mode fell from 15,738 to 3,999 because the `auto`
split in `scripts/llama-m1-decode.patch` moves part of every single-row
projection with `k` in {576, 1536} and `n >= 512` to NEON host workers:
the host share is 70% for `n <= 960` (O and down), 50% for `n <= 4096`
(gate+up combined), and 40% for `n > 4096` (the 49,152-row vocabulary
head), rounded down to a multiple of 32 rows. All modes still matched the
eight-token greedy completion.

After building the patched adapter above, with the updated `ane_driver`
already loaded, run as the benchmark user:

```sh
sudo -v
flock "$HOME/ane.lock" bash -e <<'SH'
p=/sys/module/ane/parameters/reuse_bars
old=$(cat "$p")
trap 'sudo -n tee "$p" <<< "$old"' EXIT
sudo -n tee "$p" <<< Y
python3 -B scripts/decode_split.py 4
SH
```

The driver overlaps the secondary DART invalidations with the primary
flush and still checks both completions. BAR reuse skips unchanged queue
register writes. The comparison script verifies placement counters and
greedy parity; each timing sample starts a fresh process.

### Interrupted M1 split sweep (2026-12-24)

The base M1 (T8103, Asahi Linux `7.3.8+`) shut down uncleanly during an
offline `ggml-freeane-tuning freeane-split` sweep pinned to CPUs 4–7
with seven repetitions, seed 1234 and cooldown enabled. The cause remains
unknown. Exclude the partial sweep from generated tuning tables.

| Time (HKT) | Last recorded activity |
| --- | --- |
| 14:59:53 | Last completed shape: `N=2304, K=768`. |
| 15:00:08 | After 11.9% baseline timing drift at `N=6144, K=768`, the tuner logged a 16-second cooldown. |
| 15:00:39 | Last surviving system journal entry. The next boot reported an unclean user journal. |

The next scheduled action around 15:00:24 was an ANE-only baseline
measurement. No surviving log confirms whether it started or completed.
Timing drift alone does not establish overheating. This was a single-row
(`M=1`) test, outside the [known multi-row KernelDMA hang](m1-boundaries.md#dangerous-multi-row-kerneldma-tiling-width--1).

The previous boot's journal contained no panic, Oops, OOM kill, thermal
shutdown or ANE/DART fault near the incident. Earlier DART latch messages
were hours old. The hard watchdog was disabled. No tuner core dump was
found, and `/var/crash`, `/var/lib/systemd/pstore` and `/sys/fs/pstore`
were empty after reboot.

Before retrying, capture submission and completion records outside the
timed benchmark, including timestamps, shape and host rows. Isolate
`6144×768` and check idle-resume and driver timeout handling before
resuming the full sweep.

## Where single-row time goes

[Raw timings](results/decode-ioctl.csv) from `scripts/decode_profile.cpp`
on the running M1 driver (`map_wc=N`, `poll_sleep_us=1`), pinned to CPU 4.
The static executable wraps the submit ioctl at link time. Seven trials
per shape, each rotating through 30 prepared plans eight times, or repeating
the same head/control matrix 16 times. Values are medians per call. The
weights here are constant-magnitude FP16 values with a sign check across
plans. The random input replay above is the accuracy comparison.

| N × K | Total µs | Inside ioctl µs | Logical weight GB/s |
|---|---:|---:|---:|
| 384 × 576 | 43.28 | 42.57 | 10.22 |
| 576 × 576 | 48.22 | 47.52 | 13.76 |
| 960 × 576 | 60.66 | 59.81 | 18.23 |
| 3072 × 576 | 133.57 | 132.11 | 26.50 |
| 576 × 1536 | 89.05 | 88.10 | 19.87 |
| 49152 × 576 | 1581.71 | 1568.26 | 35.80 |
| 8192 × 4096 control | 1615.57 | 1611.72 | 41.54 |

With combined QKV, 268,959,744 logical weight bytes per token take an
estimated 11.53 ms for the projections alone (23.33 GB/s). Of this, 11.39 ms
is inside synchronous ioctls, including mapping, hardware execution and
completion waiting. The 0.13 ms outside calls limits what host packing
optimizations alone can recover. At the large control's observed 41.54 GB/s
the same bytes would take 6.47 ms. That extrapolation ignores per-job costs
and does not establish a physical DRAM limit. No hardware byte counters
were used.

## Host threads and scheduling

The [three-round comparison](results/decode-policy.json) measured 57.73
tok/s forced ANE with four CPU threads, 64.08 with QKV grouping, and
82.87 with grouping and one host thread. At 82.87 tok/s the projections
account for 22.29 logical GB/s, close to the measured 23.33 GB/s replay.
This is still below the 41.54 GB/s large-matrix result. Single-thread
decode reduces thread coordination for the remaining CPU graph operations.
All forced QKV runs submitted 15,867 jobs including warmup.

CPU-only and automatic single-row CPU scheduling measured 75.78 and
83.83 tok/s respectively, both with zero ANE submissions. Host load was
3.98–6.65; the CPU baseline ranged from 69.56 to 97.14 tok/s. Earlier CPU
runs exceeded 100 tok/s, so these measurements do not establish an ANE
win across host conditions. For mixed inference, use the default policy
with four host threads. To measure genuine ANE decode use the command
above with `-t 1 -C f0 --cpu-strict 1` and `OMP_WAIT_POLICY=PASSIVE`.

After the full integration build, run `bash scripts/decode_wait.sh --current`
for a new profile and a forced ANE one-thread generation benchmark. The
script requires the cached model and uses `~/ane.lock`. `--compare` also
first runs `sudo -n -v` to cache credentials, then writes the ANE module
parameters using `sudo -n tee`; it does not work non-interactively without
that prompt.
It compares sleep and busy poll, plus 25/50/100 µs initial spin budgets if
the loaded driver exposes `poll_spin_us`. It records the starting settings,
restores them on normal or trapped exit, and never reloads the module.
Busy polling consumes CPU; use an isolated host and check restoration
after any interruption.

With `profile_submit=Y` already enabled, each `.stages` file contains
the last submission of each timed trial, read after timing stops. The
updated `ane_driver` also reports `lookup_ns`, `lock_ns` and `confine_ns`
from `profile_setup_last`. These cover buffer lookup and setup, engine
mutex acquisition, and locked device checks plus DART confinement. The
older driver reports only the task manager stages. Keep the device
exclusive: the snapshots are device-wide and separate reads can race.
Leave profiling disabled for throughput comparisons.

## Command-buffer reuse

TileDMA stages each prepared 2,304-byte command into one device-owned
buffer under the device mutex. Synchronous completion allows reuse on
the next call. This saves one GEM allocation per additional tile and
lets the driver retain the command mapping across consecutive TileDMA
jobs while still enforcing per-job DART confinement.

In [eight CPU-4 replay runs](results/decode-command.csv), alternating
before/after/after/before and then reversing that order, grouped projection
time fell from a median 16.04 to 15.85 ms (1.2%). The host was busy and
the ranges overlap. This small difference does not establish a sustained
generation speedup. The updated build passed greedy parity and measured
17.8639 versus CPU 17.8644 on four WikiText-2 chunks.
