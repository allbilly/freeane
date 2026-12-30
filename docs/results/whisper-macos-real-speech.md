# macOS independent real-speech validation

Measured 2026-12-30 with `--blocks --strict` (CPU reference, same
binary/model/settings). The clip is a distinct real utterance, not
JFK, not the heldout/quiet/silence clips, and not synthetic.

## Clip

- Source: local file `~/audio_000.wav`
  (sha256 `9b6dcda6b89f75582ff8b5739e1a521723b4db5c`, mono 44.1 kHz
  PCM16, 3.00 s). Origin is not documented in the repo; treated as
  an independent sample, not a curated dataset.
- Resampled with `ffmpeg -ar 16000 -ac 1` to
  `.ci/audio_000_16k.wav` (sha256
  `633877c24e5bc54b9c8de5d03357dcff280c272f`, mono 16 kHz PCM16,
  48000 frames). The `.ci/` copy is gitignored scratch.
- CPU transcript: "Welcome to this discussion of AI chips."

## Result

`scripts/ci_fused.py --blocks --strict` with `--clip .ci/audio_000_16k.wav`
(plus the heldout/heldout2/quiet/silence clips):

- `blocks clip4: 9 rows, max NRMSE 0.4795%, failed 0`
- `blocks extra clips: 130 vectors, max NRMSE 0.4795%`
- JFK: max NRMSE 0.3839%, failed 0

All rows pass the 0.5% NRMSE limit; histories, argmaxes and
transcripts match the CPU reference. This is one independent real
utterance, not a general WER estimate.
