# Asahi todos

Register field layouts are candidate-decoded and pending Asahi hardware
proof (see `docs/h13g-linear.md`). Hardware semantics are unproven
until mutation tests pass. Keep all unwritten bits `0` in production.

Status as of 2026-12-29 (kernel `7.3.8+`, branch
`perf/whisper-native`; `git push --dry-run` still fails on GitHub
username/auth, so the branch is not pushed): offline
harness and encoder overrides are done and CTest-verified. The Python
segment generators are now ported to `src/h13g_segments.cpp` (C++
`qkv_program`/`ffn_program`/`head_program`/`fitted_knots`), verified
byte-identical to committed `src/h13g_programs.inc` by the
`h13g-segments-cpp` CTest; the build needs no Python or NumPy. The
attention head is generated at load time; the experimental
`head_program(true)` chains three 500-query tiles into one 69-task
submission (`FREEANE_H13G_CHAIN_HEAD=1` / `ci_fused.py --chain-head`),
verified offline by the `h13g-head-chain` CTest but not on Asahi
hardware. The default remains single-tile. All 16 CTests pass in
`.ci/test-review`. The baseline
gate passed after reboot (0 bad of 18432) and `reg_probe` identity
submit passed. Asahi hybrid measured 64.00/148.12 ms (strict pass,
max 0.3326%); full registers measured 51.77/137.56 ms but fail strict
on one repeat vector (0.9760%). Host-attention acceleration was
tested and rejected (see Whisper speed parity below). `sudo -n true`
still returns `sudo: a password is required`, so no driver reload is
possible. No register mutation has been submitted. On 2026-12-29 the
opt-in chained-head hardware attempt wedged the driver (see below);
all hardware submissions are stopped until recovery (sudo reload or
reboot) and the baseline gate re-passes.

## Prerequisites

- [ ] Authorized Asahi M1 Linux access (dual-boot or remote runner)
      plus sudo driver reload; record kernel and FreeANE commit.
      Access present (`/dev/accel/accel0`, `apple,t8103-ane`); sudo
      still blocked.
- [x] Recovery procedure first: driver reload, reboot fallback,
      `/dev/accel` health check. Documented in `docs/ane-recovery.md`;
      execution still needs sudo.
- [x] Baseline gate: `chain_probe 1 --submit` passes exactly (`bad=0`)
      before any mutation. Passed 2026-12-29 on kernel `7.3.8+` at
      FreeANE `7a1b9e1` (submit 0.068 ms, 0 bad of 18432, after reboot);
      `reg_probe` identity submit also passed (guard ok).

## Offline work completed (no hardware submissions)

- [x] ORACLE simulation CTest build: 18/18 pass
      (`cmake -DFREEANE_BACKEND=ORACLE -DFREEANE_H13G_SEGMENTS=ON`,
      `ctest --test-dir .ci/oracle`). The 4 `hardware-*` tests in the
      HW build need a live driver and are not run while wedged.
- [x] `reg_probe` offline ladder (decode-only, simulation build):
      `0x002c` input/output (incl. `0x26`/`0x36` patch-cap values),
      `0x0028` input, `0x0030` input (`0x1`, `0x200`), L2 `0x4824`
      matrix/output all re-decode as single-word changes; `0x0028`
      on the output task is refused as structural; `--submit` is
      blocked in the non-HW build (exit 2). No field is promoted:
      hardware proof still requires the ladder on Asahi.
- [x] Docs audit applied: `whisper-dispatch.md` (stale
      "register segments remain experimental", CPU row absent from
      linked CSV, pre-packing 120-submission annotation, `55.23 ms`
      replaced by the 2026-12-29 `51.77/137.56 ms` run),
      `decode.md` split shares corrected to the patch's 70/50/40%
      host rule, `performance.md` KernelDMA threshold corrected
      `M > 8` → `M > 32`, `whisper-parity-plan.md` clarified that
      `--parity` checks only the graph reference in one round.
- [x] Offline FP16 Q/K precision simulation (NumPy, unit-normal
      activations): median Q·K dot error 0.03%, p99 1.8% (near-
      cancellation amplification); median softmax-probability error
      0.05%. The head program's score scaling is not visible in the
      decoded tasks (all `HALF_ONE`), so the register-attention
      precision loss cannot be localized offline; hardware proof
      still required. No hardware experiment was run.

## Register naming / hardware proof (mutation, not disassembly)

- [x] Build `reg_probe` offline first: single-word overrides,
      re-decode refusal on structural change, guarded canary buffers,
      submission timeout/watchdog, CTest round-trip.
      `scripts/reg_probe.cpp` + `reg-probe-*` CTests pass offline
      (mutation, L2, structural refusal). Submission path is gated by
      `FREEANE_CHAIN_SUBMIT_CONFIRM=1` + `FREEANE_REG_BASELINE_OK=1`
      and uses a 4096-byte guard tail and SIGALRM watchdog.
- [ ] `0x002c` patch exponents and `0x0028` TileHeight/Overlap/Pads
      on the exact-dot chain program. Offline probe ready; hardware
      blocked on baseline gate.
- [ ] `0x0030` bits `[10:0]` on dumped Whisper QKV/FFN register
      programs (two-source PE). Hardware blocked.
- [ ] L2 `0x4824` signed stride on the chain program. Offline probe
      ready (`--task matrix --addr 0x4824`); hardware blocked.
- [ ] Stride-288 H=2/H=4 cross-swap (A/B compiler, C/D forced) after
      extending `h13g::linear` with patch-exponent/L2-stride overrides.
      Encoder extension done (`LinearOverrides`: Common `0x002c` on
      input/output, L2 `0x4824` on output; default bytes unchanged,
      `h13g-linear-bytes` passes). Cross-swap hardware blocked.
- [ ] `0x002c` patch-cap test: `0x26` (256) vs `0x36` (512) on
      dual-source PE — hard silicon limit or compiler heuristic?
      Hardware blocked.
- [ ] Interpret every mutation as: correct + same latency = redundant;
      correct + different latency = scheduling; incorrect = functional
      dependency; fault = invalid.
- [ ] Promote a field from "candidate" to "hardware-proven" only
      after the full ladder: decode CI → exact baseline → single-word
      mutations → zero-mel smoke → JFK `--strict` → 7-clip strict gates.

## Whisper speed parity (runtime, separate track)

### Detailed profile steps

Asahi (run 2026-12-29, strict pass/fail as recorded above):

```bash
# Profiled native build: OpenMP OpenBLAS variant for the ggml plugin
# (serial libopenblas.so inflates CPU encode ~394 vs 194 ms).
LD_LIBRARY_PATH=$PWD/.ci/blas/usr/lib64 \
FREEANE_PROFILE=1 \
FREEANE_WHISPER_BLAS=$PWD/.ci/blas/usr/lib64/libopenblaso.so \
bash scripts/build_fused.sh .ci/whisper native
~/ane/.venv/bin/python scripts/prepare_native.py \
    .ci/whisper-ci-mnt/models/ggml-tiny.en.bin .ci/native-bundle
# Hybrid (qualified) and host-attention control:
LD_LIBRARY_PATH=$PWD/.ci/blas/usr/lib64 OPENBLAS_NUM_THREADS=4 \
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 \
~/ane/.venv/bin/python scripts/ci_fused.py \
  --binary .ci/fused-w/bin/fused-bench \
  --audio .ci/whisper/samples/jfk.wav \
  --model .ci/whisper-ci-mnt/models/ggml-tiny.en.bin \
  --encoder .ci/native-bundle \
  --dispatch .ci/fused-install/lib/libfreeane-whisper-native.so \
  --blas .ci/fused-plugins/bin/libggml-blas.so \
  --registers --register-component hybrid --strict
~/ane/.venv/bin/python scripts/whisper_profile.py \
  .ci/results/ggml-tiny.en-hybrid-native-registers-1.log \
  .ci/results/ggml-tiny.en-hybrid-native-registers--1.log \
  --register --csv hybrid-profile.csv
# Host-attention control: same command with --native --host-attention
# (no --register flag in whisper_profile.py for that parse path).
```

- [x] Collect a detailed macOS `blocks` timing profile. Done
      2026-12-29 on M1: `apple_attention_ms`/`apple_ffn_ms` timers
      added to the `__APPLE__` segment paths and parsed by
      `scripts/whisper_profile.py --blocks`; capture is
      `docs/results/whisper-macos-tiny-blocks.csv` (wall 83.23,
      encode 28.66, body 23.72, Apple attention 9.59, Apple FFN
      2.81, 6 host projections 6.63, GELU 2.34, LayerNorm 1.17,
      `--blocks --strict` max NRMSE 0.4098% over JFK + 4 extra
      clips). Host-attention control with the same build: wall
      125.60, encode 69.34, body 64.24, host attention 35.76.
- [x] Host-attention acceleration tested on Asahi — no gain; do not
      chase it. macOS host attention is faster: 35.13 ms total for
      4 blocks (8.78 ms/block; QK 2.11 + softmax 2.74 + AV 1.45
      per block) vs Asahi packed NEON 65.58 ms total (16.39 ms/block;
      QK 6.09 + softmax 2.36 + AV 6.12). The CSV `qk_avg`/`av_avg`
      values are summed over all 4 blocks by `whisper_profile.py`,
      so Asahi's per-block sub-timings must not be compared against
      those totals directly. The unpacked BLAS path (`HOST_UNPACKED`,
      tile 100 + `cblas_sgemm`) is slower on Asahi (host attention
      79.01 vs 64.44 ms) and vectorizing the `pack_kv` K-transpose
      (`pack8_scaled`) leaves QK unchanged (6.03 ms) with identical
      strict maxima. Asahi register attention (4.4 ms/block) beats
      both host paths but fails `--strict` on the repeat clip;
      remaining body gap vs macOS `blocks` is register head submit
      (11.77 ms for 4 blocks) + host projections (conv + FFN blocks
      0–1, 11.07 ms) + register out (2.57 ms).
- [ ] Fix register-attention precision so full registers passes
      `--strict` (currently fails only the repeat clip, 0.9760%, 1
      vector; register-first alone passes borderline at 0.4991%).
      Diagnostic modes show FFN register must stay at blocks 2–3:
      `hybrid-ffn1` fails repeat at 0.5613% and `hybrid-ffn0` at
      1.1239%. The suspected loss is FP16 Q/K ports in the qkv/head
      programs vs FP32 host Q/K; regenerating the head program is
      high-risk and not started.
- [x] Defensive fix (offline): Linux register-construction failure now
      falls through to host attention instead of `nullptr` →
      `aneforge: compile failed`; chained head requires both
      `FREEANE_H13G_CHAIN_HEAD=1` and
      `FREEANE_H13G_CHAIN_HEAD_CONFIRM=1`. HW compile check passes;
      ORACLE CTests 18/18. The driver ERANGE itself is still
      unexplained (installed driver differs from `~/ane_driver`).
- [ ] Validate the opt-in chained head on Asahi before enabling it by
      default: `FREEANE_H13G_CHAIN_HEAD=1` / `ci_fused.py --chain-head`
      loads a 69-task head (three tiles, separate 64 KiB query/result
      ranges) and reduces head submissions from 18 to 6 per Tiny
      register attention layer. Offline `h13g-head-chain` verifies
      task IDs, dependencies, query/output offsets and 256-byte
      alignment; scratch reuse across tiles, accuracy and speed are
      still unvalidated on hardware. Do not use it for the baseline
      until `--registers --register-component hybrid --strict` passes
      with it. Hardware attempt 2026-12-29: the 69-task submit returns
      `Numerical result out of range` (`FreeANE: attention failed
      (69 tasks)`) and wedges the driver — subsequent hybrid encoder
      construction fails at BO init. Host query/result offsets were
      fixed offline to the generator's `tile*65536` layout
      (`src/whisper_h13g.inc`, commit `5d7ceb5`). The new driver
      (`3b11b3f`) was installed and the baseline gate re-passed
      (`0 bad of 18432`) and hybrid `--strict` passed, but the
      double-confirmed chained-head retest returned the same ERANGE
      and wedged the device again. The ERANGE is driver-version
      independent; unproven hypothesis: 192 KiB banks 6/7 (vs 64 KiB
      single-tile) trigger `iommu_map_sgtable` `-ERANGE` at submit.
      No further chained-head submissions until the ERANGE root cause
      is identified offline. `--chain-head` is hard-disabled in
      `scripts/ci_fused.py` (parser error, exit 2) until the fix is
      proven to belong in FreeANE's bank allocation or in the driver;
      the double confirmation alone did not prevent a wedge. Offline
      identification (`docs/chained-head-erange.md`): the 192 KiB
      mapping hypothesis is rejected (`ane_check_sizes` passes for 69
      tasks, reserve/vm span ample, mapping failure would not wedge);
      the wedge proves a TM-run DART fault followed by a drain
      `-ERANGE` in `ane_dart_drain_fault`. Remaining candidates: driver
      drain IOVA masking (unmasked 64-bit error address) and FreeANE
      tile-first `header[2]` bit 3; fault bank/status/IOVA unknown
      until a reboot with sudo captures `dmesg`. Next step prepared:
      `scripts/chained-head-capture.sh` (pre/post `sudo dmesg`,
      baseline gate, hybrid `--strict` control, one diagnostic
      `--chain-head` attempt via `FREEANE_CHAIN_HEAD_DIAGNOSTIC=1`);
      blocked on user reboot + sudo password.
- [ ] Reprofile `blocks`; reduce intermediate transfers, host GELU,
      normalization, and per-program overhead. Profile now collected
      (see above); reduction still open. Apple attention segments
      (9.59 ms) dominate body, then host FFN blocks 0-1 projections
      and GELU (6.63 + 2.34 ms).
- [ ] Pursue fewer intermediate materializations / accurate fusion
      across adjacent stages, preserving FP32-sensitive bias/residual
      placement. Unblocked: the macOS `blocks` profile is collected;
      fusion experiments still need `--strict` + 5% gates.
- [ ] Validate on additional independent real speech (not just JFK /
      synthetic clips). Blocked on the 7-clip strict gate setup.
- [ ] Gate: `python3 .ci/matched.py` + `--strict` (0.5% NRMSE,
      histories/argmaxes/transcripts) with both encoder and wall medians
      within 5% of the contemporaneous fastest fused reference before
      changing any default.
