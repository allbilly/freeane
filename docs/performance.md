# M1 measurements: SmolLM2 and GGML matmul

Two experiments answer different questions. `llama-bench` measures the entire
model. The [roofline](#prepared-matrix-multiplication) times individual GGML
graphs with synthetic inputs at the model's projection sizes. Do not convert
the graph rates into expected tokens/s.

## Model throughput

SmolLM2-135M-Instruct F16, 134,515,008 parameters, Asahi Linux `7.1.13+`,
base M1 T8103. Both rows used the same dynamic `llama-bench` build with four
threads pinned to CPUs 4-7 and `-fa 1`. The CPU directory excluded the FreeANE
plugin (`-dev none -ngl 0`); FreeANE used `-dev FreeANE -ngl 99`.
The default warm-up was enabled. CPU ran first, then FreeANE. The ratio uses
the two medians, with no discarded trials.

| Workload | Backend | Trial 1 | Trial 2 | Trial 3 | Median tok/s | Relative to CPU |
| -------- | ------- | ------: | ------: | ------: | -----------: | --------------: |
| pp512    | CPU     | 177.715 | 218.260 | 206.423 |      206.423 |           1.00x |
| pp512    | FreeANE | 348.453 | 344.238 | 349.706 |      348.453 |           1.69x |
| tg128    | CPU     | 117.618 | 113.248 | 109.862 |      113.248 |           1.00x |
| tg128    | FreeANE |  42.538 |  33.211 |  43.317 |       42.538 |           0.38x |

The [saved samples and host readings](results/smollm2.json) are from the
2026-12-19 05:22 UTC paired run with llama.cpp `7c36cef95` and the Linux
runtime committed as `d85e45a`. The same hardware plugins were used for
the separate matrix sweep below.

One-minute load before CPU and FreeANE was 1.66 and 2.39 respectively. The
NAND sensor read 50.2 and 51.8 C. CPU and ANE temperatures were unavailable.
CPU prefill varied from 177.7 to 218.3 tokens/s. Treat the speedup as
specific to this shared, unpinned-clock run. It is not a regression threshold.

The separate `llama-simple` check compared the greedy completion after the same
32-token prompt. Both produced ` people to read.\n\nThe first` in eight tokens.
FreeANE reported 1,704 submissions. This checks one continuation, not general
model quality. The benchmark timing excludes this check.

### Reproduce

From FreeANE on an M1 with the module loaded, using the llama.cpp `freeane` branch:

```sh
bash scripts/ci_llamacpp.sh ~/llama.cpp
```

The script verifies the pinned [model](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/tree/9e6855bc4be717fca1ef21360a1db4b29d5c559a),
tests linked and dynamic backends, and writes `.ci/results/{CPU,FreeANE}.out`
and `.ci/results/host.log`. The committed JSON keeps the sample arrays and
relevant settings without local paths. The flags `-p 512 -n 128` produce two
separate benchmark rows.

## Prepared matrix multiplication

![Measured throughput versus logical arithmetic intensity](roofline-compare.png)

For `Y[M,N] = X[M,K] W[N,K]^T`, `X` and `Y` are FP32 and `W` is FP16.
The following are median microseconds per synchronous `ggml_backend_graph_compute`
call. Shorter is better. The [CSV](results/roofline.csv) includes all 165
paired trials across 55 shapes.

| Projection  | N    | K    | CPU M=1 | ANE M=1 | CPU M=512 | ANE M=512 |
| ----------- | ---: | ---: | ------: | ------: | --------: | --------: |
| Q / O       |   576 |  576 |   34.29 |   86.88 |   5752.85 |   4979.31 |
| K / V       |   192 |  576 |   30.17 |   83.73 |   1969.20 |   4952.74 |
| FFN up/gate |  1536 |  576 |   54.29 |  161.60 |  15292.61 |   9165.02 |
| FFN down    |   576 | 1536 |   47.34 |  153.03 |  15372.36 |   6244.56 |
| Vocabulary  | 49152 |  576 | 1341.71 | 5002.57 | 721425.89 | 276302.86 |

At M=512, FreeANE led on four projections, reaching 145.08 GFLOP/s on
FFN down. CPU led on K/V and reached 59.24 GFLOP/s on FFN up/gate.
The vocabulary projection uses three 16,384-column stripes. Its 512-row
point measures computing logits for every row; inference can request fewer.

At M=1 the driver still processes a 32-row tile and pads N and K below 768.
Only one output row is useful. At M=512 all 16 row batches are full. This helps
explain the direction of the model results, but the sweep does not isolate
submission, padding or memory costs. The synthetic benchmark uses writable
weights, so FreeANE also checks cached weight snapshots on reuse. Read-only
file-backed model weights can avoid that comparison.

The CPU uses a persistent four-thread pool. Each graph gets one untimed call
to prepare weights and compare results. Each trial averages eight calls;
the first backend alternates between trials. The maximum relative L2 error
against GGML CPU was 0.00031238 (limit 0.01). The [run log](results/roofline-host.log)
records 6,650 submissions, load 1.31 to 2.93 and NAND temperatures 50.0 to
55.4 C. The sweep ran separately from the model benchmark on the shared host.

The chart counts one multiply and one add as two useful operations:

```text
F = 2 M N K
B = 4 M K + 2 N K + 4 M N
intensity = F / B
rate = F / (1000 * median_microseconds)     # GFLOP/s
empirical roof(I) = min(max(rate), I * max(rate / intensity))
```

Each backend's roof uses maxima over its own **shape medians**. The slope
counts each logical tensor once. It excludes padding, cache comparisons,
scratch space and repeated reads of the weights. It is not a memory counter.
The curves summarize observed points and cannot predict performance outside
this sweep. FreeRKNPU's FP16 activation byte count does not apply here.

### Regenerate the sweep and chart

Run the integration command above first. Use a fresh output directory to
preserve the published data. Record host load and available sensors before
and after the run. Keep other ANE clients closed.

```sh
bin="$PWD/.ci/dl/bin"
c++ -O3 -std=c++17 -I"$HOME/llama.cpp/ggml/include" scripts/roofline.cpp \
    -L"$bin" -Wl,-rpath,"$bin" -lggml -lggml-base -o .ci/roofline
OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 .ci/roofline "$bin" > .ci/results/roofline.csv
uv run --no-project --with matplotlib==3.11.2 python scripts/plot_roofline.py \
    .ci/results/roofline.csv .ci/results/roofline.png
```

To redraw only the published chart, pass `docs/results/roofline.csv` as input.
Matplotlib is needed only to plot. The sweep uses the hardware plugins directly.
