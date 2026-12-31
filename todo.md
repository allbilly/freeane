# Asahi M1 — open work only

Finished work is archived in
[docs/results/register-completed-2026-12-31.md](docs/results/register-completed-2026-12-31.md)
and [docs/results/asahi-reg-631fbbd.md](docs/results/asahi-reg-631fbbd.md).
Compiler provenance Steps 5–8 are done locally; all fields remain
candidate-only pending Asahi hardware proof, unwritten bits `0`.

## Safety (before any hardware work)

- Do not retry the banned set: H=8 add, PadTop, PadBottom=1, bit 0,
  flag 256, patch `0x02`, transposed DMA-plane descriptors.
- Follow [AGENTS.md](AGENTS.md) and [ANE recovery](docs/ane-recovery.md);
  check the baseline before each experiment. Stop at the first fault.

## Open

- [ ] **Push and validate hosted artifacts.** `ci/h13-batch`
  (Steps 5–8) and this branch are unpushed — the user must push
  (no credentials in this session). Then download the hosted
  `h13-compiler` artifacts and decode-validate with
  `scripts/decode_hwx_all.py` / `scripts/h13_common_decode.py`.
- [ ] **Asahi hardware proof.** Authorized sudo access required.
  Run the baseline gate first, then single guarded mutations for:
  padding fields (decode-only; ANECCompile rejects nonzero `conv`
  pads), transpose bit 9 (never emits; bits 8/10 captured in Step 8),
  and `0x36` (compiler never emits; hardware-only evidence).
- [ ] **Merge order (CI-first, linear only).** Diagnose
  `perf/whisper-native` Linux ARM build failure first, then
  `integrate/perf` → `integrate/ready` → `fea/whisper-fused` →
  `fea/whisper-abi` → `perf/whisper-native`; rebase `perf/whisper`,
  `integrate/h12`, `integrate/quant`, `integrate/swiglu`,
  `fea/h12` onto the new `main`.

## Rules

- Python-first verification for every ANE submission: printable
  descriptor, host oracle, single guarded dump, baseline-gated.
- Apply the [validation ladder](docs/h13g-linear.md) before
  production use: decode CI → exact baseline → single-word
  mutations → zero-mel smoke → JFK `--strict` → seven-clip
  `--strict`. Promote a field to "hardware-proven" only after it.

## Deferred

Resume [speculative decoding](docs/m1-speculation.md) only when a
suitable draft/target pair is available.
