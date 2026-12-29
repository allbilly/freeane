# Asahi todos

Register field layouts are candidate-decoded and pending Asahi hardware
proof (see `docs/h13g-linear.md`). Hardware semantics are unproven
until mutation tests pass. Keep all unwritten bits `0` in production.

## Prerequisites

- [ ] Authorized Asahi M1 Linux access (dual-boot or remote runner)
      plus sudo driver reload; record kernel and FreeANE commit.
- [ ] Recovery procedure first: driver reload, reboot fallback,
      `/dev/accel` health check.
- [ ] Baseline gate: `chain_probe 1 --submit` passes exactly (`bad=0`)
      before any mutation.

## Register naming / hardware proof (mutation, not disassembly)

- [ ] Build `reg_probe` offline first: single-word overrides,
      re-decode refusal on structural change, guarded canary buffers,
      submission timeout/watchdog, CTest round-trip.
- [ ] `0x002c` patch exponents and `0x0028` TileHeight/Overlap/Pads
      on the exact-dot chain program.
- [ ] `0x0030` bits `[10:0]` on dumped Whisper QKV/FFN register
      programs (two-source PE).
- [ ] L2 `0x4824` signed stride on the chain program.
- [ ] Stride-288 H=2/H=4 cross-swap (A/B compiler, C/D forced) after
      extending `h13g::linear` with patch-exponent/L2-stride overrides.
- [ ] `0x002c` patch-cap test: `0x26` (256) vs `0x36` (512) on
      dual-source PE — hard silicon limit or compiler heuristic?
- [ ] Interpret every mutation as: correct + same latency = redundant;
      correct + different latency = scheduling; incorrect = functional
      dependency; fault = invalid.
- [ ] Promote a field from "candidate" to "hardware-proven" only
      after the full ladder: decode CI → exact baseline → single-word
      mutations → zero-mel smoke → JFK `--strict` → 7-clip strict gates.

## Whisper speed parity (runtime, separate track)

- [ ] Reprofile `blocks`; reduce intermediate transfers, host GELU,
      normalization, and per-program overhead.
- [ ] Pursue fewer intermediate materializations / accurate fusion
      across adjacent stages, preserving FP32-sensitive bias/residual
      placement.
- [ ] Validate on additional independent real speech (not just JFK /
      synthetic clips).
- [ ] Gate: `python3 .ci/matched.py` + `--strict` (0.5% NRMSE,
      histories/argmaxes/transcripts) with both encoder and wall medians
      within 5% of the contemporaneous fastest fused reference before
      changing any default.
