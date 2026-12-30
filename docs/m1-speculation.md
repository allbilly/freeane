# M1: transformer scheduling and speculative decoding

**Prompt lookup helped most when the model repeated text.** At width 4,
FreeANE gained about 9% on each of two ordinary prompts and 3.90× on
the repeat control. All 72 measured pairs matched greedy output.
The [offline analysis](#offline-scheduling-evidence) examines how Apple
scheduled a different workload, Qwen3 with a DFlash draft. Its timings
are outside the scope of the SmolLM2 benchmark.

## SmolLM2 greedy prompt lookup

[Paired measurements](results/m1-spec-lookup.csv) use the Asahi CI
`llama.cpp` build `6267a94ca505c5ce82e7a6a71f7e566130cb8aff`, its
FreeANE plugin (SHA-256 `9979bf638b12b25183ff2a3a3d4679dced06c34640b880b02b683d14833ae7aa`)
and SmolLM2-135M-Instruct F16. This is an opt-in probe alongside CI.
It uses llama.cpp's batch API directly. It does not run DFlash or require
the Qwen3 weights.

Use an existing `.ci/dl/bin` hardware CI build and matching headers.
The [runner](../scripts/spec_lookup.py) expects the CI model at
`~/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf`. The
[benchmark](../scripts/spec_lookup.cpp) uses the llama.cpp batch API
from the revision recorded in `.ci/results/llama-revision.log`.
From the FreeANE root, on a healthy T8103 with `build/chain_probe`,
follow the [driver safety checks](ane-recovery.md) and run:

```bash
set -eo pipefail
mkdir -p .ci/spec-headers
git -C ~/llama.cpp archive "$(head -1 .ci/results/llama-revision.log)" \
    include ggml/include | tar -x -C .ci/spec-headers
g++ -O3 -std=c++17 -I.ci/spec-headers/include -I.ci/spec-headers/ggml/include \
    scripts/spec_lookup.cpp -L.ci/dl/bin -Wl,-rpath,"$PWD/.ci/dl/bin" \
    -lllama -lggml -lggml-base -o .ci/spec-lookup
python3 scripts/spec_lookup.py --submit | tee .ci/results/spec-lookup-paired.csv
```

The runner explicitly loads only the CPU plugin for the CPU control.
Each FreeANE process needs a passing baseline first. The default FreeANE
policy handles one-token decode on CPU and eligible batched matmuls on
ANE. `max_logged_submissions` is the largest teardown counter for the
**whole process**, including prefill, controls and warmups. It is repeated
across prompts. Raw token IDs and logs stay under `.ci/results/spec-paired`.

Each trial prefills a prompt, takes the first greedy token, then times
64 further tokens, including proposal search, verification, greedy
selection and KV rollback. This fixed-length test ignores stop tokens.
Width includes the pending token: width 8 can propose up to seven
additional tokens. The draft copies the continuation of the longest
matching 2–12 token suffix from earlier in the prompt or generation.
The verifier accepts the matching prefix and emits its own next token.
Rejected KV entries are discarded before the next call.

Four threads on cores 4–7, flash attention, one excluded warmup pair
and four measured pairs per prompt, alternating which mode goes first.
Throughput uses median elapsed time; speedup is the median of paired
time ratios. `matching_pairs` compares all 65 token IDs within each pair,
`cpu_matches` compares speculative output with the first CPU greedy run.
This verifies the tested sequences only. Small changes can reflect clock
or scheduling noise. The repeat prompt is a deliberate high-acceptance
control and should be reported separately.

### Paired results

All 60 FreeANE pairs and 12 CPU pairs matched, including against CPU
greedy output. All five FreeANE baseline gates returned 0 bad of 18432.

| Verification width | Printing press | Python | Repeat control |
|---:|---:|---:|---:|
| 2 | 1.063× | 1.112× | 2.007× |
| 4 | 1.090× | 1.092× | 3.896× |
| 8 | 1.048× | 1.115× | 6.337× |
| 16 | 1.008× | 1.102× | 8.811× |
| 32 | 0.970× | 1.076× | 8.598× |

These are FreeANE paired speedups. The width 8 measurements show why
acceptance matters:

| Prompt | Accepted / proposed | FreeANE greedy tok/s | FreeANE lookup tok/s | CPU lookup vs CPU greedy |
|---|---:|---:|---:|---:|
| Printing press | 5/53 | 83.77 | 89.48 | 0.661× |
| Python | 9/48 | 85.35 | 94.12 | 0.714× |
| Repeat control | 56/56 | 82.90 | 527.51 | 1.379× |

For the repeat control the verifier needed eight calls to produce 64
tokens. Prose still needed 59 calls. Doubling the width from 8 to 16
doubled the prose proposals to 106 with no additional accepted tokens.
FreeANE greedy throughput drifted
from roughly 84 to 69 tokens/s during the sweep. Width 4 is a reasonable
starting point for a larger prompt set. Two ordinary prompts are insufficient
to select a production default or establish a general speedup.

## Offline scheduling evidence

The [task census](results/m1-sd-schedule.csv) compares five M1 DFlash HWX
programs with commands generated in FreeANE. `stack.json` identifies the
Qwen3-0.6B target, capacity 256, block 8 and LUT6 weights. Reproduce with
NumPy, the local `mlx-ane-sd` cache and a current FreeANE test executable.
The [analyzer](../scripts/h13g_schedule.py) needs `stack.json` and
`programs/*/hwx/model.hwx`. Neither benchmark needs the separate Qwen3
or DFlash `model.safetensors` files. Those weights are cached locally
under `~/.cache/huggingface/hub/`; clearing them breaks the original
`mlx-ane-sd` weight links until the pinned snapshots are restored.

```sh
python3 -m scripts.h13g_schedule ~/mlx-ane-sd/.asahi/m1-full-ane-cache \
    --linear .ci/native-runtime/test-h13g-linear
```

The script verifies the HWX hashes, extracts `__text`, follows task links
and counts header bindings. No HWX is submitted. `read_bound` counts
descriptors with at least one source binding; `write_bound` counts those
with an output binding. Neither counts bytes, coefficient fetches or host
submissions. Register state includes prior writes until replaced.

| Apple program | Tasks | Read bound | Write bound | Candidate attention groups |
|---|---:|---:|---:|---:|
| Target layers 0–13 | 2492 | 390 | 114 | 14 |
| Target layers 14–27 | 2504 | 388 | 113 | 14 |
| Draft | 369 | 72 | 19 | 3 |
| Projector | 74 | 5 | 8 | 0 |
| Vocabulary head | 595 | 2 | 595 | 0 |

In both target chunks the first group begins at zero-based task 79.
Groups repeat every 177 tasks, versus every 119 in the draft. Within
each of the 31 groups (28 in the two target chunks and 3 in the draft):

* Sixteen tasks have `(width, Cin, Cout) = (264, 128, 8)`. This fits
  16 heads scoring 256 cached positions plus 8 new ones, head width 128.
* Six intervening tasks are consistent with the mask/softmax portion
  of `mlx-ane-sd/scripts/macos_m4_coreml_models.py`. Their individual
  opcodes have not been proved. In the first target group, task 100 has
  an output binding to bank 3.
* Sixteen tasks have `(128, 264, 8)`, consistent with multiplying
  probabilities by values. The two sets use NE kernel word `0x10082`
  and first coefficient binding `0x23` (bank 3 enabled). KDMA lane 0
  base (`0x1f848`) descends by 256 and 576 bytes respectively, matching
  the size word (`0x1f888`) throughout both runs. The latter equals
  264 FP16 elements rounded up to 64 bytes. The script checks every run.

FreeANE's [Whisper head](../scripts/h13g_head.py) uses this same binding
and kernel word on 14 of 23 tasks, including the final weighted sum. Its
500-query tile splits work across key ranges. The eight-task FreeANE
linear chain has two such bindings too, so the signature alone cannot
identify attention. Geometry and ordering matter.

### Feed-forward fusion

All 28 target layers show a 36-task sequence with **no output bank
binding**. Each triplet contains two `1024 → 256` palette projections
and one planar task (`PE.Config = 0x80004`). The projections differ
in the nonlinear field of `NE.MAC` (`0x101c00` versus `0x121c00`).
The first triplet orders the ordinary projection first, the next eleven
reverse that order. Twelve slices of 256 cover the 3072-wide intermediate.
This matches the source expression `silu(gate(z)) * up(z)` followed by
the down projection. The `ffn_groups` column counts this exact pattern.
The missing output bindings support testing a fused gate/up/multiply
on FreeANE before materializing both intermediates in host buffers.
They do not prove which physical memory holds each temporary.

### Vocabulary projection

The vocabulary head uses 594 palette tasks (`0xc800 = 0x66`, coefficient
lane enabled): 593 output slices of 256 channels and one of 128 cover
151,936 logits. The first target chunk has only 114 write-bound tasks
across 14 layers. These observations suggest testing **shared intermediate
buffers across heads** and **keeping the verifier's logits on device
until top-1 selection** for greedy decoding. A full vocabulary projection
still has to be computed. Neither these counts nor the LUT6 graph establish
the latency of a fused F16 implementation.

## SmolLM2 DFlash/DFlash2: no public draft; training plan

No DFlash or DFlash2 draft exists for SmolLM2. The official
[z-lab/dflash](https://github.com/z-lab/dflash) supported-model lists
(Qwen, Gemma, MiniMax, Kimi, GPT-OSS, Llama-3.1-8B, GLM, Alpamayo for
DFlash; Qwen3.8/3.6, GLM-5.3, MiniMax, Muse-Glimmer and others for
DFlash 2) contain no SmolLM2 entry, and Hugging Face API searches for
`SmolLM2-DFlash`, `SmolLM2-DFlash2`, `135M-DFlash` and similar spellings
return 0 results. The local cache holds only the Qwen3 pair
(`mlx-community/Qwen3-0.6B-bf16` and
`orestis-z/dflash-qwen3-0.6b-microcycle-dflash`). The Qwen3 draft cannot
be reused: Qwen3-0.6B has hidden size 1024 and vocab 151936, whereas
SmolLM2-135M-Instruct has hidden size 576, 30 layers and vocab 49152.
A DFlash draft is conditioned on the target's hidden features, so it is
target-specific.

The public `z-lab/dflash` repo contains inference only (`model.py`,
`model_mlx.py`, `cli.py`, `benchmark.py`) — no trainer. Train **DFlash
first**, then DFlash 2 as an upgrade; do not start with DFlash 2.

### Pilot plan (paper: arXiv:2602.06036)

1. **Target representation.** Train against the Hugging Face
   `HuggingFaceTB/SmolLM2-135M-Instruct` BF16 weights, not the FreeANE
   GGUF — the draft needs hidden states from every layer, which the GGUF
   path does not expose. The GGUF remains the verification benchmark.
2. **Target-aligned data.** The paper used ~800K samples (Nemotron
   Post-Training V2 + CodeAlpaca) with **responses generated by the frozen
   target itself**. Start with a 100K pilot (the paper's ablation subset).
3. **Cached hidden features.** Extract 5 hidden-feature layers uniformly
   spaced between the second layer and the third-to-last layer (e.g.
   indices 1, 6, 11, 16, 21 for 30 layers), fuse them with a projection,
   and cache offline; storage grows linearly with the feature count.
4. **Draft and objective.** 5 draft layers, **block size 16** trained and
   tested at the same size (larger training generalizes to smaller
   inference blocks, not vice versa). Random anchor tokens, mask the rest
   of the block, predict the next 15 in parallel, bidirectional within the
   block with no cross-block leakage. Inject the fused target context into
   the K/V of **every** draft layer. Position-decaying loss (γ = 7 for
   block 16), max sequence 3072, 512 anchors per sequence, 6 epochs,
   AdamW lr 6×10⁻⁴, gradient clip 1.0, cosine schedule with 0.04 warmup.
5. **Evaluate losslessly.** Report acceptance length τ and paired speedup
   against greedy on GSM8K/Math500/HumanEval/MT-Bench plus a broader
   prompt set than the two ordinary prompts in the lookup benchmark.
   Verification must keep output identical under greedy and sampled
   decoding.

### DFlash 2 upgrade

Add Inco's path selector (top-16 candidates per position, adjacent-pair
scoring, ~+2M params) and two-tap dynamic convolution before/after
attention and FFN (~+3% params on their Qwen3-4B model). On Qwen3.5-4B
that gave +1.05 acceptance length over DFlash; there is no SmolLM2
evidence yet.

### Reality check

The paper trained on H200 GPUs; training 800K samples on this M1 CPU is
not viable — a GPU rental is required even for the 100K pilot. FreeANE /
llama.cpp does not expose target hidden states to a draft, so the first
prototype should be Transformers/MLX, with a GGUF `draft-dflash` port
afterward. This section is a plan only: no SmolLM2 draft has been trained
or tested here.
