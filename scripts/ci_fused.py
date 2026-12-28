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


def check_variants(args, audio, out):
    """Untimed prefix and repeat checks against the same CPU binary."""
    counts = []
    worst = 0.
    for label, pcm in (("prefix", audio[:80000*4]), ("repeat", audio + bytes(16000*4) + audio)):
        for mode in ("cpu", "ffn"):
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("WHISPER_", "FREEANE_", "ANEFORGE_", "GGML_"))}
            if args.blas:
                env["GGML_BACKEND_PATH"] = str(args.blas.resolve(strict=True))
            if mode == "ffn":
                env["FREEANE_FFN"] = "1"
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace"
                p = subprocess.run([args.binary, args.model, "0", "1", trace], input=pcm,
                                   capture_output=True, env=env, timeout=180, check=True)
                log = (p.stderr+p.stdout).decode()
                (out / f"{args.model.stem}-{mode}-{label}.log").write_text(log)
                text = re.search(r"^run [\d.]+ (.*)$", log, re.M)[1]
                v = int(re.search(r"vocab (\d+)", log)[1])
                a = np.fromfile(trace, "<f4").reshape(-1, v).astype(float)
                if not len(a) or not np.isfinite(a).all():
                    raise RuntimeError("invalid logits")
                if mode == "cpu":
                    ref, expected = a, text
                    counts.append(len(a))
                else:
                    if (not re.search(r"FreeANE FFN: (1|3) completed submissions", log)
                            or text != expected or not np.array_equal(a.argmax(1), ref.argmax(1))):
                        raise RuntimeError(f"{label} FFN validation failed")
                    worst = max(worst, max(np.linalg.norm(a-ref, axis=1)/np.linalg.norm(ref, axis=1)))
    print(f"FFN extra clips: {sum(counts)} vectors, max NRMSE {worst:.4%}")
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aneforge", type=Path, help="ANEForge dispatch dylib for matched comparison")
    parser.add_argument("--ffn", action="store_true", help="also test hybrid FFN fusion")
    for key in ("binary", "model", "audio", "encoder", "blas", "metal", "matmul"):
        parser.add_argument("--" + key, type=Path, required=key in ("binary", "model", "audio"))
    parser.add_argument("--strict", action="store_true", help="require all selected FreeANE fusion modes to pass")
    args = parser.parse_args()
    if not args.encoder and (not args.ffn or args.aneforge):
        parser.error("provide --encoder for full fusion or --ffn for hybrid only")
    with wave.open(str(args.audio)) as wav:
        if wav.getparams()[:4] != (1, 2, 16000, 176000):
            raise ValueError("expected whisper.cpp samples/jfk.wav")
        audio = (np.frombuffer(wav.readframes(176000), "<i2").astype("<f4") / 32768.).tobytes()
    out = Path(".ci/results")
    out.mkdir(parents=True, exist_ok=True)
    modes = {"cpu": args.blas}
    if args.encoder:
        modes["fused"] = args.blas
    if args.ffn:
        modes["ffn"] = args.blas
    if args.aneforge:
        modes["aneforge"] = args.blas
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
            if mode == "ffn":
                env["FREEANE_FFN"] = "1"
            if mode == "aneforge":
                env["ANEFORGE_ENCODER"] = str(args.encoder.resolve(strict=True))
                env["ANEFORGE_DYLIB"] = str(args.aneforge.resolve(strict=True))
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace"
                p = subprocess.run([args.binary, args.model, "1" if mode == "metal" else "0",
                                    "7", trace], input=audio, env=env, capture_output=True, timeout=180)
                log = (p.stderr + p.stdout).decode(errors="replace")
                (out / f"{prefix}-{mode}-{turn}.log").write_text(log)
                p.check_returncode()
                evidence = {"fused": "FreeANE fused encoder: 7 completed submissions",
                            "ffn": r"FreeANE FFN: (7|21) completed submissions",
                            "aneforge": "aneforge: encoder ready",
                            "metal": r"using (MTL\d+|Metal) backend",
                            "matmul": r"FreeANE: [1-9]\d* device submissions"}
                if mode in evidence and not re.search(evidence[mode], log):
                    raise RuntimeError(f"{mode} missing hardware evidence")
                if mode in ("cpu", "fused", "aneforge", "ffn") and args.blas and "using BLAS backend" not in log:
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
                if mode == "fused" and turn == 1:
                    fused = a
                if mode == "aneforge":
                    print("Identical to fused logits:", np.array_equal(a, fused))
                if not np.isfinite(a).all() or not np.array_equal(a.argmax(1), ref.argmax(1)):
                    raise RuntimeError(f"{mode} invalid logits or argmax mismatch")
                errors[mode].extend(np.linalg.norm(a-ref, axis=1) / np.linalg.norm(ref, axis=1))
    median = {k: statistics.median(t for t, _ in v) for k, v in times.items()}
    for k in sorted(times, key=median.get):
        print(f"{prefix} {k}: total {median[k]:.2f} ms, encode "
              f"{statistics.median(e for _, e in times[k]):.2f} ms, "
              f"{median['cpu']/median[k]:.2f}x CPU, max NRMSE {max(errors[k]):.4%}")
    if args.ffn:
        errors["ffn"].append(check_variants(args, audio, out))
    failed = [m for m in ("fused", "ffn") if m in errors and max(errors[m]) >= .005]
    if failed:
        print("FAILED numerical qualification:", ", ".join(failed))
        if args.strict:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
