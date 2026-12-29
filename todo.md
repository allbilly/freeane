# Asahi todos

Register field layouts are candidate-decoded and pending Asahi hardware
proof (see `docs/h13g-linear.md`). Hardware semantics are unproven
until mutation tests pass. Keep all unwritten bits `0` in production.

Status as of 2026-12-29 (kernel `7.3.8+`, FreeANE `cbc263a`): offline
harness and encoder overrides are done and CTest-verified; the baseline
gate passed after reboot (0 bad of 18432) and `reg_probe` identity
submit passed. Asahi hybrid measured 64.00/148.12 ms (strict pass,
max 0.3326%); full registers measured 51.77/137.56 ms but fail strict
on one repeat vector (0.9760%). `sudo -n true` still returns
`sudo: a password is required`, so no driver reload is possible. No
register mutation has been submitted.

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

- [ ] Collect a detailed macOS `blocks` timing profile (not yet done).
      Pulled evidence is only the detailed host-attention profile
      (`docs/results/whisper-macos-tiny-host.csv`: encode 70.31, body
      65.01, host attention 35.13) plus the `blocks` summary
      28.94/83.72 ms in `docs/whisper-parity-plan.md`. The
      host-attention profile is not enough: `blocks` moves attention
      and late FFNs to ANE, changing the stage mix. Need a per-stage
      `blocks` breakdown on an M1 macOS machine, same protocol as the
      Asahi profile: ANE attention/FFN per block, host projections
      (conv + FFN blocks 0–1), LayerNorm, GELU, bias/residual,
      intermediate transfers, outside-body cross-K/V, decode, and
      submission overhead, with `--strict` pass recorded. Until then,
      Asahi fusion choices are guided only by the summary and the
      host-attention profile.
- [ ] Reprofile `blocks`; reduce intermediate transfers, host GELU,
      normalization, and per-program overhead. Blocked on an M1 macOS
      machine (Asahi hybrid already validated, 64.00/148.12 ms).
- [ ] Pursue fewer intermediate materializations / accurate fusion
      across adjacent stages, preserving FP32-sensitive bias/residual
      placement. Blocked on the macOS `blocks` profile.
- [ ] Validate on additional independent real speech (not just JFK /
      synthetic clips). Blocked on the 7-clip strict gate setup.
- [ ] Gate: `python3 .ci/matched.py` + `--strict` (0.5% NRMSE,
      histories/argmaxes/transcripts) with both encoder and wall medians
      within 5% of the contemporaneous fastest fused reference before
      changing any default.
