"""Opt-in hardware benchmark. Requires a trusted, matching external encoder."""
import argparse
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import wave

import numpy as np
from ci_whisper import WORDS


def main():
    parser = argparse.ArgumentParser()
    for key in ("binary", "model", "audio", "encoder", "blas", "metal", "matmul"):
        parser.add_argument("--" + key, type=Path, required=key in ("binary", "model", "audio", "encoder"))
    parser.add_argument("--strict", action="store_true", help="require every fused logit NRMSE < 0.005")
    args = parser.parse_args()
    with wave.open(str(args.audio)) as wav:
        if wav.getparams()[:4] != (1, 2, 16000, 176000):
            raise ValueError("expected whisper.cpp samples/jfk.wav")
        audio = (np.frombuffer(wav.readframes(176000), "<i2").astype("<f4") / 32768.).tobytes()
    out = Path(".ci/results")
    out.mkdir(parents=True, exist_ok=True)
    modes = {"cpu": args.blas, "fused": args.blas}
    if args.metal:
        modes["metal"] = args.metal
    if args.matmul:
        modes["matmul"] = args.matmul
    times = {m: [] for m in modes}
    errors = {m: [] for m in modes}
    prefix = args.model.stem
    for turn in (1, -1):
        for mode in list(modes)[::turn]:
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("WHISPER_", "FREEANE_", "ANEFORGE_", "GGML_"))}
            if modes[mode]:
                env["GGML_BACKEND_PATH"] = str(modes[mode].resolve(strict=True))
            if mode == "fused":
                env["FREEANE_ENCODER"] = str(args.encoder.resolve(strict=True))
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace"
                p = subprocess.run([args.binary, args.model, "1" if mode == "metal" else "0",
                                    "7", trace], input=audio, env=env, capture_output=True, timeout=180)
                log = (p.stderr + p.stdout).decode(errors="replace")
                (out / f"{prefix}-{mode}-{turn}.log").write_text(log)
                p.check_returncode()
                evidence = {"fused": "FreeANE fused encoder: 7 completed submissions",
                            "metal": r"using (MTL\d+|Metal) backend",
                            "matmul": r"FreeANE: [1-9]\d* device submissions"}
                if mode in evidence and not re.search(evidence[mode], log):
                    raise RuntimeError(f"{mode} missing hardware evidence")
                if mode in ("cpu", "fused") and args.blas and "using BLAS backend" not in log:
                    raise RuntimeError("BLAS missing")
                runs = re.findall(r"^run ([\d.]+) (.*)$", log, re.M)
                enc = re.findall(r"encode time =\s+([\d.]+)", log)
                if len(runs) != 7 or len(enc) != 7 or any(
                        " ".join(re.findall(r"\w+", text.lower())) != WORDS for _, text in runs):
                    raise RuntimeError(f"{mode} transcript or timings failed")
                times[mode].extend((float(t), float(e)) for (t, _), e in zip(runs[2:], enc[2:]))
                init, vocab = re.search(r"init ([\d.]+) vocab (\d+)", log).groups()
                print(prefix, mode, "init ms", init, flush=True)
                a = np.fromfile(trace, "<f4").reshape(-1, int(vocab)).astype(float)
                if len(a) < 20 or (args.model.name in ("ggml-tiny.en.bin", "ggml-base.en.bin") and len(a) != 25):
                    raise RuntimeError("incomplete logit trace")
                if mode == "cpu" and turn == 1:
                    ref = a
                if not np.isfinite(a).all() or not np.array_equal(a.argmax(1), ref.argmax(1)):
                    raise RuntimeError(f"{mode} invalid logits or argmax mismatch")
                errors[mode].extend(np.linalg.norm(a-ref, axis=1) / np.linalg.norm(ref, axis=1))
    median = {k: statistics.median(t for t, _ in v) for k, v in times.items()}
    for k in sorted(times, key=median.get):
        print(f"{prefix} {k}: total {median[k]:.2f} ms, encode "
              f"{statistics.median(e for _, e in times[k]):.2f} ms, "
              f"{median['cpu']/median[k]:.2f}x CPU, max NRMSE {max(errors[k]):.4%}")
    if max(errors["fused"]) >= .005:
        print("Fused encoder FAILED numerical qualification")
        if args.strict:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
