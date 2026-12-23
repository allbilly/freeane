# M1 prefill: where the 512-token prompt spends its time

**[Asahi replay and optimization results](asahi/README.md)** now cover the
same adapter, plus a separate uninstrumented comparison.
The [published Asahi run](../../performance.md#model-throughput)
used llama.cpp `7c36cef95`, before shared-input matmul fusion. Its median
1,255 tok/s corresponds to 408 ms per prompt. A 2,000 tok/s target allows
256 ms. The first question is how much of that roughly 152 ms gap remains
with the newer adapter. The second is how much time is inside FreeANE calls.

## Controlled comparisons on macOS

Apple M1 MacBook Air, macOS 27.3 (26C62), FreeANE `482ac68`, llama.cpp
`157b99a2567228179a40ff3391d8ae2e0ab8fe56`, four threads, Flash Attention on,
SmolLM2-135M-Instruct-F16.gguf (SHA-256
`5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30`).
One warm-up, then five timed prompts per mode. Medians below. The CPU run
uses a separate directory without the FreeANE plugin; `-ngl 0` alone still
produced ANE calls in a preliminary run.

| Adapter and mode | tok/s | Prompt ms | Calls | Submissions | Inside `freeane_run` ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU only | 561 | 912.0 | — | — | — |
| Current, native | 2,466 | 207.6 | 151 | 151 | 106.3 |
| Current, split32 | 922 | 555.5 | 151 | 2,371 | 457.8 |
| Old, native | 2,199 | 232.8 | 211 | 211 | 123.2 |
| Old, split32 | 713 | 718.3 | 211 | 3,316 | 599.2 |

[Current trials](trials.csv) · [Old adapter trials](old-adapter/trials.csv) ·
[CPU benchmark](cpu-bench.json) · [Native benchmark](native-bench.json) ·
[Split benchmark](split32-bench.json)

`split32` keeps the same graph and weights but calls the runtime separately
for each consecutive 32-row slice. The 148 full-size calls each become 16
submissions; the final three single-row calls stay single. The extra time
inside the calls (~352 ms) accounts for nearly all the wall-time change
(~348 ms). This measures the combined cost of more calls, repeated surface
transfers and smaller compiled programs on macOS. It does **not** model
Linux ioctl latency, Linux double buffering, or an Apple hardware task count.

Swapping only the adapter object saved about 25 ms at native batch sizes.
The newer adapter also detects read-only macOS mappings, so the difference
cannot all be assigned to fusion. The modes ran sequentially on a shared
host; the slow first old-adapter trial is retained. No Asahi speedup is
inferred from these measurements.

## What to profile on Asahi

The [native](native.csv) and [split32](split32.csv) traces contain one row
per outer FP32 `freeane_run`, in execution order, **including warm-up**.
The M=1 vocabulary call ends each prompt. Each entry includes host scaling,
transfers, synchronous execution and readout. The logger writes after the
timer stops. `other_ms` is wall time minus the sum of these intervals:
attention, scheduling, adapter copies, logging and other uninstrumented work.
It is neither CPU utilization nor a measurement of CPU kernels alone.

| M | N | K | Likely role | Calls/prompt | Native ms | Split32 ms |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 512 | 576 | 576 | Q and O | 60 | 30.22 | 136.36 |
| 512 | 384 | 576 | K + V | 30 | 11.64 | 63.16 |
| 512 | 3072 | 576 | up + gate | 29 | 35.69 | 156.40 |
| 512 | 576 | 1536 | down | 29 | 24.60 | 98.29 |
| 1 | 3072 | 576 | final up + gate | 1 | 0.37 | 0.33 |
| 1 | 576 | 1536 | final down | 1 | 0.24 | 0.20 |
| 1 | 49152 | 576 | vocabulary | 1 | 3.49 | 3.43 |

Times are medians of per-prompt sums by shape; medians need not add.
Roles are inferred from dimensions and order. The trace shows a 384-column
projection and a separate 576-column projection, **not** one 960-column QKV.
The 512-row vocabulary microbenchmark is absent from this model workload.

1. Compare the shape sequence before changing the encoder. Look for 384
   and 3072 columns instead of separate 192 and 1536 calls. Linux may issue
   more submissions for a given shape, including three vocabulary stripes.
2. Compare native `other_ms` against the 256 ms budget. Subtract it from
   256 to get the time available for matmuls. If it already exceeds the
   budget, profile host work before tuning the command stream.
3. Rank Linux shapes by their summed time. On this Mac, up/gate and Q/O
   account for ~227 ms of the split penalty. For those shapes, separately
   time host packing, blocking submit and output conversion on Linux.
   Account for overlap. Linux `split32` also removes overlap across slices;
   compare native Linux against native macOS first.
4. Test linked passes with distinct input and output offsets before timing
   them. The [current probe](../../simulation.md) reuses the same buffers.
   A correct final buffer cannot prove that 16 different row groups ran.
   Require the normal `MUL_MAT` sweep and greedy check plus an uninstrumented
   benchmark before claiming any gain. The trace itself does not check logits.

## Compiler artifacts

[ports/](ports/) contains the exact seven staged runtime-weight MIL programs
and `NetworkStatusList` JSON from the loaded Apple models. Filenames use
the **compiled** row capacity (32 for the M=1 calls). The JSON gives operand
names, dimensions and byte strides. No weights or activations are included.
The in-memory compiler staging directory exposed `model.mil` and `net.plist`
but no HWX. The offline `mil-hwxc` at `2d0814f` rejected all seven with
`h13.matmul-outside-envelope` for two runtime operands. The [constant-weight
example](../../../scripts/h13_hwx_dump.sh) uses different operands and shapes.
Do not treat it as the task schedule for this run.

[asahi-registers.csv](asahi-registers.csv) compares all 464 decoded register
writes of one 32-row `h13g::linear` pass across current and older shapes.
Task indices 0–3 mean input, matrix, bias, output. Offsets are command bytes,
sizes are words, register addresses and values are hex. The 16,384 column
case is one vocabulary stripe. This is generated from the Linux encoder on
the host; it is neither a hardware capture nor Apple HWX.

## Reproduce

From the repository root, with the matching llama.cpp checkout, run one
ANE client at a time. Use a fresh trace directory. The script relinks a copy
of the dynamic adapter with [timing instrumentation](../../../scripts/prefill_trace.cpp).
It expects the standard `ci_llamacpp.sh` build and FP32 activations.
The Linux path pins CPUs 4–7.

```sh
bash scripts/ci_llamacpp.sh "$HOME/llama.cpp"
bash scripts/prefill_trace.sh .ci/pp-current
c++ -std=c++17 -Isrc scripts/prefill_registers.cpp src/h13g_linear.cpp \
    src/h13g_model.cpp -o .ci/prefill-registers
.ci/prefill-registers > .ci/registers.csv
diff -u docs/results/pp512/asahi-registers.csv .ci/registers.csv
```

To reproduce the old adapter comparison, keep the same benchmark executable
and change only the adapter object. The JSON `build_commit` identifies the
executable in both runs. The only file changed between the two llama.cpp
revisions is `ggml/src/ggml-freeane/ggml-freeane.cpp`.

```sh
git -C "$HOME/llama.cpp" show 7c36cef95:ggml/src/ggml-freeane/ggml-freeane.cpp |
  c++ -x c++ -c - -std=c++17 -O3 -DNDEBUG -fPIC -DGGML_BACKEND_BUILD \
    -DGGML_BACKEND_DL -DGGML_BACKEND_SHARED -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED \
    -I"$HOME/llama.cpp/ggml/src" -I"$HOME/llama.cpp/ggml/include" -Iinclude -o .ci/old-adapter.o
PREFILL_ADAPTER_OBJECT=.ci/old-adapter.o bash scripts/prefill_trace.sh .ci/pp-old
```

To recompute `trials.csv` and the shape totals without hardware, run
`python3 scripts/prefill_summary.py docs/results/pp512` and repeat with
`docs/results/pp512/old-adapter`. The saved benchmark JSON omits the local
model directory. Keep raw `.log` files and local binaries out of commits.
