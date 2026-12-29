# Whisper: qualifying a full encoder graph

## Objective and baseline

Start from the generated graph in `src/whisper_mil.inc`. Keep the qualified
native host attention encoder available as the control. Keep the checkpoint,
decoder, audio context, public dispatch ABI and CPU reference fixed.

Fresh M1 macOS comparison at `09f456c`, stock whisper.cpp `c331e9ca`,
F16 English checkpoints, JFK (11 s), four threads, greedy, flash attention,
BLAS loaded. Each mode ran twice, in forward and reverse order, two warmups
then eight measured windows per round. Times are medians in ms. Encode is
whisper.cpp's encoder timer including CPU cross-K/V. Wall is `whisper_full`
measured around the call, excluding initialization and logit capture.

| Path | tiny encode | tiny wall | base encode | base wall |
|---|---:|---:|---:|---:|
| CPU | 123.19 | 184.15 | 275.92 | 375.36 |
| Native, host attention | 74.19 | 136.73 | 148.28 | 246.59 |
| Generated FreeANE graph | 16.20 | 75.80 | 36.51 | 136.00 |
| FreeANE with external MIL | 17.05 | 84.90 | 36.55 | 134.99 |
| ANEForge | 17.24 | 82.95 | 35.60 | 129.82 |

All three fused paths gave identical raw logits for each model. Against CPU,
10/25 tiny rows and 7/25 base rows failed the strict `< 0.005` condition.
The worst rows were 1 and 25 respectively (one-based), at 3.0579% and
1.9127%. Native peaked at 0.2824% and 0.1937% on this clip. Normalized JFK
transcripts and raw argmaxes agreed. Token histories were not captured.

**Proposed speed criterion:** within 5% of the fastest matched fused median
for each model on **both** encode and wall time, confirmed in another
reversed round. This run implies roughly 17.00/37.37 ms encode and
79.59/136.32 ms wall for tiny/base. Recompute against contemporaneous
controls. Report p90 and cold initialization separately. A single fast
sample or a faster decoder cannot qualify an encoder. Note:
`scripts/ci_fused.py --parity` only enforces the 5% bound against the
`reference` (generated-graph) run in a single round — it does not pick
the fastest fused median or require a reversed round, so the full
criterion still needs manual comparison.

## Where the time goes

Separate instrumented runs, mean ms over eight warm invocations. Device
evaluation includes synchronous runtime overhead. Component times are
inside the dispatch path; they exclude CPU cross-K/V and decoding.

| Component | tiny | base |
|---|---:|---:|
| Native encoder body | 65.84 | 142.46 |
| Host attention | 36.37 | 80.50 |
| Projection device evaluations | 12.82 | 28.03 |
| Projection transfers and conversions | 5.08 | 10.80 |
| GELU with bias | 7.00 | 14.90 |
| Other bias/residual operations | 1.95 | 3.90 |
| LayerNorm | 1.37 | 2.68 |
| Full graph evaluation with surface transfers | 11.24 | 24.97 |

Even removing all host attention at zero added cost leaves 29.47/61.96 ms
in the native body. The projection evaluations alone exceed the entire
fused device path. Preserve graph-wide fusion for the speed candidate.
Use host substitutions for attribution and as a fallback if needed.

## Precision review

The pinned GGML CPU code (`ggml/src/ggml-cpu/vec.h`, `ggml-cpu.c`) enables
`GGML_GELU_FP16`. Between -10 and 10 it rounds the input to FP16, indexes a
table computed from `0.5*x*(1+tanh(sqrt(2/pi)*x*(1+0.044715*x*x)))` and
returns a half-rounded result. Outside the interval it selects zero or the
input. FreeANE's MIL generator requests `EXACT`. Previous local GELU fits
used `x*Phi(x)` as the target. A smaller error against that function need
not improve agreement with GGML.

The following diagnostics kept the native ANE projections and changed
selected **host** arithmetic. One JFK trace per model, 25 rows each. Values
are maximum raw decoder-logit NRMSE vs CPU. These are sensitivity tests,
not fused ANE measurements. Changes can cancel, so do not sum the errors.

| Host arithmetic | tiny.en | base.en |
|---|---:|---:|
| Native control | 0.2824% | 0.1937% |
| Replace tanh GELU with erf GELU | 0.5736% | 1.5412% |
| Half-round tanh GELU inputs/outputs in table range | 0.2678% | 0.2779% |
| Half-round QKV, scores, probabilities and value product, FP32 accumulation | 0.1184% | 0.2253% |
| Combine the preceding two half-rounding tests | 0.1700% | 0.2763% |
| Also round LayerNorm stages, preserving FP32 square and variance | 0.2694% | 0.4746% |
| Also round position sum, projected branches and residual sums | 0.3735% | 0.7418% |

The half-rounding probes use FP32 softmax math and do not model ANE
interpolation, accumulation or compiler fusion. Separately casting all F32
position, bias and norm parameters to F16 changed no values in these two
checkpoints. Spending extra work on their storage precision is low priority.

Late LayerNorm needs care in a simulator. On native JFK inputs, the final
centered magnitude reached 632/1221, well outside the range whose square
fits in F16. A naive half-square simulation fails catastrophically. Running
the isolated final MIL norm on M1 with half-rounded native inputs instead
gave **local** errors of 0.0660%/0.0649% against high-precision math on the
same inputs. Dividing input by eight and epsilon by 64 gave the same errors.
This does not establish the internal hardware precision. It rules against
using the naive overflow simulation to justify a host split.

## Full graph experiments

On M1, changing all six/eight MIL `gelu` modes to `TANH_APPROXIMATION`
gave bit-identical JFK logits to `EXACT`. Writing the tanh expression as
primitive MIL operations reduced the worst errors to 1.1323%/1.1392%.
It still missed 3/25 and 7/25 decoder rows. In an initial screening round
(two warmups, five measured runs), encode rose from 16.66 to 19.60 ms and
35.95 to 41.45 ms. This is an accuracy control, too expensive to ship as is.

To rank individual sites, a host probe replaced one native GELU at a time
with interpolation of the 33 measured Apple knots, using half-rounded
inputs and outputs and ReLU tails. Conv1 alone gave 2.2616%/1.8944%;
conv2 gave 0.8176%/1.5852%. Among individual FFNs, block 1 was worst for
tiny (0.5238%), block 2 for base (0.7450%), zero-based. The last block
gave 0.2170%/0.1742%. Interpolation is approximate; verify site rankings
in the actual graph across independent clips before selecting a policy.

### Most promising candidate: five explicit activations and scaled V

Use the explicit tanh expression at conv1, conv2 and FFNs 0–2. Keep the
compiler GELU elsewhere. In each block multiply V weights and bias by 64,
divide the attention output weight by 64 and leave its bias unchanged.
This scales the **values**, not the softmax probabilities. The trial used
local derivatives of the external MIL bundle, loaded by FreeANE. The
original checkpoints and production generator are unchanged.

Second matched run, same measurement protocol, 16 warm samples per path.
Use these controls for the candidate comparisons because machine load
changed between runs. Each entry is encode / wall in ms.

| Path | tiny.en | base.en | Worst NRMSE tiny / base | Failed rows tiny / base |
|---|---:|---:|---:|---:|
| CPU | 110.80 / 163.14 | 234.18 / 315.71 | reference | 0 / 0 |
| Generated graph | 15.86 / 67.82 | 34.70 / 119.67 | 3.0579% / 1.9127% | 10 / 7 |
| ANEForge | 15.96 / 68.34 | 34.60 / 115.77 | 3.0579% / 1.9127% | 10 / 7 |
| Five explicit sites + V×64 | 18.47 / 70.43 | 37.95 / 119.46 | 1.0025% / 0.8600% | 2 / 1 |
| All explicit sites + V×64 | 19.17 / 71.77 | 41.06 / 125.85 | 0.9494% / 0.9774% | 3 / 3 |

The five-site candidate was within 3.9%/3.2% on wall time, but 16.4%/9.7%
slower on encode. The proposed 5% budget requires saving another
1.81/1.62 ms on encode. Raw argmaxes and transcripts matched. Failing
rows were tiny 1 (1.0025%) and 5 (0.6268%), base 10 (0.8600%) in both
directions. The two other JFK variants and independent speech remain
untested in that run. Do not optimize for these row numbers.

FP16 folding is lossy. Round-tripping the scaled output projection weights
changed 63,861/589,824 tiny coefficients and 176,566/1,572,864 base
coefficients, including 46/127 nonzeros rounded to zero. Relative weight
errors were only 0.00175%/0.00207%, but isolate the effect. Test 1×, 16×,
32× and 64× with a control using the round-tripped weights at unit V scale.
Compare with undoing the scale on the small merged `P @ V` result before
the unchanged output projection. Check intermediate ranges and compiler
lowering. Avoid an extra pass over the much larger probability tensor.

## Three-clip qualification

The in-memory generator reproduced the external five-site bundle's JFK
logits bit for bit for both checkpoints. Extending testing to all 162
rows changed the ranking. The table gives the worst relative error across
the three clips, then the number of failed rows. All variants below keep
five explicit sites and the same decoder. These are M1 screening results.

| Variant | tiny.en (80) | base.en (82) |
|---|---:|---:|
| Unit V scale | 2.2255%, 12 | 2.4177%, 18 |
| V×16 | 2.8087%, 17 | 1.1029%, 7 |
| V×32 | 2.9503%, 14 | 1.1741%, 6 |
| V×64 | 3.1899%, 16 | 0.8600%, 6 |
| Round-trip output weights only, unit V | 2.0061%, 14 | 2.5149%, 19 |
| Undo V×64 before output projection | 3.0961%, 18 | 1.2787%, 6 |
| V×64 with exp/reciprocal GELU formula | 1.8487%, 10 | 0.7197%, 5 |

The channels-first and packed-QKV variants separately reproduced the
V×64 error profile. Neither improved encoder medians on both models in
the screening run. Explicit sigmoid led to a mismatch on the tiny prefix.
The evidence does not support changing the default. All candidate
comparisons must include token histories and the additional clips.

## Per-block fusion results

The strongest accuracy-qualified configuration in the three-clip test
was `FREEANE_NATIVE_GRAPH=blocks`. It uses an ANE attention program per
block with V×64, and a separate ANE FFN program starting at block 2.
LayerNorm, residuals, attention output bias and FFN down bias stay in FP32
on the host. Moving the attention output bias into the half graph failed
two tiny.en rows in the attention-only trial. Starting the FFN segments at
block 0 or 1 also failed. The segmented FFNs compute the tanh GELU using
`x / (1 + exp(-1.59576912*x*(1+0.044715*x*x)))`. The first two FFNs
and the convolution activations retain the native FP32 implementation.

New M1 comparison, same 16-sample reversed-order protocol, encode / wall
in ms. Compare within this table to control for host load.

| Path | tiny.en | base.en |
|---|---:|---:|
| CPU | 118.02 / 175.12 | 264.33 / 353.65 |
| Native | 68.55 / 123.98 | 141.85 / 234.37 |
| Device attention | 32.71 / 88.35 | 66.34 / 160.76 |
| Device attention + late FFNs | 28.94 / 83.72 | 54.45 / 140.78 |
| Generated full graph (fails accuracy) | 16.13 / 70.86 | 35.37 / 125.59 |
| ANEForge (fails accuracy) | 16.16 / 70.96 | 35.50 / 126.10 |

The segmented path completed 12/16 submissions per window, including
4/6 attention and 2/4 FFN programs. It still exceeds the 5% speed
budget by 12.00/17.31 ms of encode time. The most important open problem is reducing the number of
intermediate materializations while preserving host-sensitive arithmetic.
Putting all transformer layers in a single graph after native convolutions
was faster in screening, but failed the numerical gate on both models.

`--blocks --strict` passed the 162 original vectors plus 132 additional
vectors, including exact callback histories, raw argmaxes and transcripts.
Worst relative error by clip:

| Clip | tiny.en | base.en |
|---|---:|---:|
| JFK | 0.1750% | 0.2973% |
| First 5 seconds | 0.4878% | 0.1861% |
| Repeat with 1 s silence | 0.4506% | 0.1551% |
| Synthetic speech, Samantha | 0.2312% | 0.3732% |
| Synthetic speech, Daniel | 0.2710% | 0.3361% |
| Samantha at 1/16 amplitude | 0.4017% | 0.1982% |
| 5 s silence | 0.2286% | 0.1124% |

The two `say` voices were also used in screening. These are regression
fixtures, not a held-out real-speech evaluation. Results do not establish
WER, multilingual quality, small-model precision or Asahi performance.
The tiny prefix is close to the 0.5% limit. Automatic segment selection
is limited to the base Apple M1 on macOS and F16 tiny.en/base.en headers.
The tables above use “Native” for the earlier host attention control.

### Activation fitting

`python3 scripts/gelu_lut.py train.npy test.npy --export fitted.npy`
simulates half-precision interpolation offline. It uses NumPy and SciPy;
`--reference ggml` approximates GGML's half table with FP32 tanh, while
`--reference erf` reproduces the original mathematical target. Use
`--apple apple.npy` for a measured 33-knot control. The exported fixed
domain has 33 little-endian half values from -4 to 4. The other grid and
tail variants are simulations only. No device installation is implied.

With 50,000 samples per convolution/FFN site, fitting on tiny JFK and
evaluating on base JFK yielded 0.1593% activation error for the fixed
domain vs 0.2034% for Apple knots. The two-table residual simulation gave
0.0324%. These pooled activation numbers are dominated by large values;
they cannot substitute for per-site checks or the decoder gate.

## Experiment checklist

1. **Make the gate apply to the candidate.** Have `scripts/fused_bench.cpp`
   record the callback's `tokens_cur[].id` history and length beside each
   raw row. In `scripts/ci_fused.py`, extend `check_variants` to graph
   candidates, set the correct graph environment for each clip, and
   verify completion counts, finite rows, exact histories, raw argmaxes,
   transcripts and maximum per-row `||candidate-CPU||₂ / ||CPU||₂ < 0.005`.
   Preserve JFK, prefix and repeat (162 rows total across the two models).
   Add independent speakers, quiet speech, long speech and silence; lock a
   held-out set before tuning. Keep the known-failing speed reference out
   of the candidate's pass/fail decision. Record errors even when timings
   look good. Reject failed dispatches or silent fallback.
2. **Locate the remaining error in the five-site graph.** Reproduce it in
   `EncoderMIL` behind an experimental option, using named projections
   (the external bundle and generator emit Q and V in different orders).
   Require matching logits to the trial before tuning. Run the scale
   controls above, then save matching
   inputs at conv1, conv2 and each attention/FFN residual boundary. Feed
   each measured output to a common high-precision suffix and the same
   decoder; compare with replacing only that stage using the same input.
   Rank by worst decoder-row error and failed-row count, separately for
   each model. Compare split and intact graphs first: an extra output can
   change fusion and rounding. Use the native controls to estimate the
   cost of each fix before expanding the experiment.
3. **Recover accuracy on device.** Fit activation candidates against the
   GGML FP16 tanh table including tails. Start with the two convolutions
   and early FFNs. Evaluate a cheap residual correction only at sites
   whose replacement improves the decoder. For attention, measure
   `softmax` row sums, small probabilities, `P @ V` and saturation per
   head. Distinguish scaling V and undoing it in the output weights from
   scaling P itself. Avoid moving score matrices to the host. If base still
   fails, isolate residual additions and LayerNorm separately; test folding
   the norm affine transform into following projections, checking rounding
   against the original. Reject any overflow, nonfinite output or unstable
   improvement on independent clips.
4. **Pay for the extra math.** Test a single packed QKV convolution with
   a zero key bias. Separately keep each head channels-first: compute
   `Kᵀ Q` as `[1500,500]`, softmax along keys, then `V @ P` as `[64,500]`.
   Compare with `EncoderMIL::attention` at the existing three tiles.
   Check compiled transposes, spills, task count and actual latency;
   eliminating a MIL transpose may change nothing on hardware. Measure
   each change alone, then together. Keep one submission if possible.
   If only a small host correction qualifies, time its transfers and
   second submission against the same budget before pursuing it.
5. **Qualify and port.** Repeat matched reversed-order CPU/native/fastest
   fused/candidate runs with identical checkpoints, PCM, settings, decoder
   and BLAS. Require both gates on both models. Keep the default unchanged
   if either fails. Validate on Asahi separately with measured hardware
   completions. Direct custom coefficients remain experimental: verify
   actual BAR mapping, lane replication and untouched bytes before replay.
   Offline HWX does not establish live macOS behavior. A custom-table
   compiler route is useful only after it can run the target curve.
