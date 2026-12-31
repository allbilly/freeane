# Native register status 2026-12-31 (moved from `todo.md`)

Finished narrative, kept out of `todo.md` which holds open items only.
All fields remain candidate-only pending Asahi hardware proof;
unwritten bits stay `0` in production.

## Status as of 2026-12-30 (kernel `7.3.8+`)

The explicit Tiny.en register path passed 80/80 strict vectors and
the native build passed 24/24 CTests. The
[Whisper guide](../whisper-dispatch.md#m1-asahi-tinyen-validation)
distinguishes the automatic hybrid from the optimized register run.
The chained-head wedge was resolved. Follow the
[recovery procedure](../ane-recovery.md) and check the baseline
before each hardware experiment.

## Status update 2026-12-31 (recorded on `ci/macos-hosted`, not yet merged here)

The self-programmed hardware variants were executed baseline-gated
on Asahi and recorded in `docs/results/asahi-reg-631fbbd.md` on
that branch — patch/tile, broadcast, patch-limit (P3.1: `0x26` and
`0x36` both `0 bad of 864`), cross-swaps, and transpose masks
(bit 9 fetch mask, bit 10 write window). Compiler provenance
Steps 5–8 (`docs/results/h13-step{5,6,7,8}-macos.md` on
`ci/macos-hosted`) capture transpose bits 8/10 and the stride-288
pair locally; bit 9, `0x36`, and nonzero pads never emit. The
checklist in `todo.md` stays open here until the `ci/macos-hosted`
evidence is merged; all fields remain candidate-only pending
Asahi proof.
