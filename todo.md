# Asahi M1 work remaining

**Priority: establish register semantics.** Preserve the fast Whisper
configuration as a regression baseline. Expanded speech coverage is a
separate accuracy goal. [Completed work and measurements](docs/results/asahi-reg-631fbbd.md)
live in the results log.

**Hardware safety:** recovery and the [row-zero comparison](docs/results/asahi-reg-631fbbd.md#row-zero-hardware-comparison)
passed after the H=8 add returned 30 bad outputs. Do not retry that submission or the earlier PadTop fault.
Keep H=8 and both padding fields offline. Follow [AGENTS.md](AGENTS.md)
and [ANE recovery](docs/ane-recovery.md) before any future hardware work.
A passing baseline alone does not resolve the H=8 discrepancy.

## Self-programmable on Asahi (no macOS needed)

Descriptor generation and guarded hardware probing are done here, not
on macOS: `scripts/asahi_channel.py`, `scripts/h13_common_decode.py`,
`scripts/h13g_regs.py`, and `scripts/asahi_channel_probe.py` build H13
descriptors directly (H=2/H=4, step 288/304, patch `0x26`/`0x36`,
flags 0/4/8/64/128). Every submit is Python-validated first,
baseline-gated (`0 bad of 18432`), single ioctl, stop on first fault,
and a wedged device is recoverable by unbind/bind
(`docs/ane-recovery.md`). `~/ANEForge/aneforge/build.py` refuses
non-darwin, so genuine ANECCompile exports are the only macOS-only
part; `~/ane` and `~/allbilly_ane-hwx-parser-updates` are HWX
parsers/examples, not descriptor generators.

## Python-first verification

Verify every ANE submission in Python first (printable descriptor,
host oracle, single guarded dump) before any C++ hardware run —
see AGENTS.md rule 0. `scripts/kdm_conv_probe.py` already verifies
KDM kernel/repack/pack/unpack for conv1 geometry (single and
multi-chunk); C++ conv1 failures traced to mel input in manual
invocations missing the `ci_fused` env, not the KDM path.

## Register research — hardware evidence required (self-programmable)

- [ ] **Patch and tile geometry (`0x002c`, `0x0028`).** Derive predictions
      for patch exponents, tile height, overlap and padding that produce
      distinguishable boundary outputs, using the self-programmed
      probes (`scripts/h13_patch_tile_probe.py`, H=2/H=4; H=8 offline
      only, do not retry). Compare with independent captures generated
      here; [passing exact-dot mutations](docs/results/asahi-reg-631fbbd.md#measured-mutations)
      establish compatibility only. Use existing captures for padding.
- [ ] **Broadcast and transpose (`0x0030[10:0]`).** Self-programmable
      probes only; bits 8, 9, 10 remain candidate-only. Bits 1 and 5
      repeated the respective source rows on hardware. Bit 4 broadcasts
      the first source's W (H=4 dump, 0 bad of 576 against the corrected
      oracle). **2026-12-31 guarded submits** (H=4, step 288, patch
      `0x26`, channel mode): flag 4 (bit 2, Src1 D) `0 bad of 1152`
      — Src1 D broadcast matches the expected oracle in this layout;
      flag 8 (bit 3, Src1 C) `576 bad of 1152` — plane 0 matches
      expected/control, plane 1 all differ; offline decomposition:
      Src1 frozen at value 36 (L2 offset 296) for all rows, Src2 at
      `(plane+y)*288+2x`, so bit 3 freezes Src1 for planes >0 rather
      than broadcasting the plane (freeze model, not plain broadcast).
      Bit 0 wedged at H=2 and H=4; do not retry. Bits 8, 9, 10 need
      self-programmed transposed/multi-channel descriptors (prior
      transposed attempts wedged; recover by unbind/bind and stop on
      first fault). For each remaining bit, record which broadcast or
      permutation prediction matches observed data; keep ambiguous
      bits unassigned.
- [ ] **Two-source patch limit (`0x26` vs `0x36`).** Determine whether
      256 versus 512 elements reflects a hardware limit or a compiler
      choice. H=2/4 cannot distinguish them (H=6 W=64 discriminator
      dumps were byte-identical). Seek independent full-patch evidence
      with exact FP16 sums and per-element outputs via self-programmed
      guarded probes; H=8 is offline-only and must not be retried. The
      [H=8 mismatch count](docs/results/asahi-reg-631fbbd.md#fixed-producer-and-rounding-controls-offline)
      is consistent with multiple rounding rules.

- [ ] **Compiler cross-swaps (channel stride 288).** Self-programmed
      generated pairs passed on hardware (`0x4824` signed proof,
      H=2/H=4, step 288, patch `0x26`/`0x36`) — cross-swaps are
      self-programmable. Only a *genuine* ANECCompile export pair
      (matching width, different second-source row strides) needs
      macOS: `~/ANEForge/aneforge/build.py` refuses non-darwin.
      Until a macOS capture exists, generated stride-288 descriptors
      stay offline-only synthetic tests for the compiler-pair claim;
      hardware-proven generated pairs do not prove compiler provenance.

**Truly needs macOS (only):** genuine ANECCompile exports / compiler
provenance. Everything else above is self-programmable on Asahi with
Python-first, baseline-gated, single-ioctl guarded probes.

Keep unverified fields at candidate status and unwritten bits zero.
Apply the [validation ladder](docs/h13g-linear.md) before production use:
decode CI, exact baseline, isolated mutations, zero-mel, JFK `--strict`
and seven-clip `--strict`. Stop at the first fault.

## Whisper — expanded accuracy coverage

The [fast register run](docs/whisper-dispatch.md#m1-asahi-tinyen-validation)
passed **80/80** JFK, prefix and repeat vectors at **29.91 ms encode,
81.27 ms wall**. Preserve that result and report speed separately from
accuracy on additional clips.

- [x] **Qualify the original register and hybrid schedules on seven clips.**
      **Closed 2026-12-31 as qualified-by-split:** pure `--registers`
      and `hybrid` cannot be qualified (device FP16 accumulation in
      register attention, decoder-amplified); host attention for
      layers 0-2 (`last-split`) is required. `projections`, `split`,
      and `last-split` pass all 118 vectors on seven clips.
      The [expanded Asahi suite](docs/results/asahi-reg-631fbbd.md#seven-clip-screen)
      uses substitute speech fixtures. Require matching transcripts, histories and argmaxes
      plus NRMSE below 0.5% on every vector. Report encode and wall time
      for each passing schedule. [Late-split](docs/results/asahi-reg-631fbbd.md#split-ffn-precision-correction)
      and [projections](docs/results/asahi-reg-631fbbd.md#attention-precision-correction)
      passed on hardware as alternatives. The [FP32 CPU FFN](docs/results/asahi-reg-631fbbd.md#offline-decoder-qualification)
      passed 118/118 with simulated attention; device accuracy and timing
      remain unmeasured.
      - **Current build (2026-12-31):** `projections` passes all 118
        vectors on seven clips (max NRMSE 0.3326%); `last-split`
        (register attention layer 3 only) also passes all 118
        (max 0.3618%); `split` (host attention all layers + split FFN
        layers 2-3) also passes all 118 (max 0.3326%). Original
        register still fails prefix (3) and repeat (2), max 0.8544%;
        hybrid fails prefix (1), max 0.5261%; `late-attn-split`/
        `late-split` fail clip2 (max 0.5497%); `first` (layer 0 only)
        fails clip1 (max 0.7319%); `attention` (register attention,
        host FFN) fails 6 vectors, max 0.7034% — attention is the
        error source, not FFN. Per-layer Python diagnosis
        (`scripts/register_head_fp16_probe.py`, LN-weighted input):
        layer 0 FP16-QK NRMSE 1.06%, layers 1-3 <= 0.29% — layer 0
        is the dominant error source; v_target/safe knobs are
        power-of-two invariant. Split-K QKV (`scripts/register_splitk_probe.py`)
        gains only 1.06% -> 0.91% (sequential model) and nothing in
        the blocked model (0.398% single pass). Magnitude split
        implemented for layer 0 (two passes, host FP32 accumulation,
        n=2 bias correction) improved JFK/repeat but worsened clips
        (clip2 max 1.4044%) — rejected and reverted. Layers 0-1
        magnitude-split: 7 failed total (prefix 2, repeat 1, clip1 2,
        clip2 2) — also rejected and reverted. Channel-halves split-K
        layers 0-1: repeat passes but prefix 2 / clip1 2 / clip2 1
        fail (max 0.9155%) — rejected and reverted. Channel-halves
        split-K all four layers: 4 failed (prefix 2, clip1 1, clip2 1,
        max 0.8219%) — also rejected and reverted. Magnitude-split all
        four layers: 5 failed (prefix 1, clip1 2, clip2 2, max
        0.9868%) — also rejected and reverted. Channel-halves split-K
        layers 2-3 only: 4 failed (prefix 1, repeat 1, clip2 2,
        max 0.9917%) — also rejected and reverted. Out-projection
        diagnosis (`scripts/register_out_probe.py`): FP16 out-projection
        adds only 0.02-0.08% extra NRMSE — QKV/head accumulation
        dominates, so no targeted correction qualifies pure register.
        Host attention for layers 0-2 is required; qualified
        configuration is `projections`, `split`, and `last-split`
        (all 118 vectors; `last-split` retested 2026-12-31, max 0.3618%).
        clip2 (quiet) diagnosis: isolated layer 2 is 0.07-0.13% and
        layer 3 is 0.21-0.38% under quiet/heavy inputs in Python; the
        layer 2->3 chain probe (`scripts/register_chain_probe.py`)
        gives encoder-output NRMSE 0.08-0.14% — the `late-split`
        clip2 logit failure (0.5497%) is decoder amplification of
        layers 2+3 register errors, not single-layer error. Hybrid
        prefix diagnosis: layer 1 isolated is 0.21-0.36%, chain 1-3
        encoder NRMSE is 0.05-0.06% — hybrid's 0.5261% logit failure
        is decoder amplification, not a layer-1 correction target.
        Host attention layers 0-2 (`last-split`) is the qualified
        configuration.
        Device bias is unscaled. Diagnostic prints removed and
        `last-split` retested clean. Pure-register qualification is
        blocked by device-intrinsic FP16 accumulation error; host
        attention for layer 0 is required.

## Deferred

Resume [speculative decoding](docs/m1-speculation.md) only when a suitable
draft/target pair is available.
