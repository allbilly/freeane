"""Opt-in hardware benchmark. Requires a trusted, matching external encoder."""
import argparse
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import tempfile
import wave

import numpy as np
from ci_whisper import WORDS


def validate_ports(model, bundle):
    # Upstream only passes port lengths to the loader. Ensure that the actual
    # GGML destination has the same shape before launching an external encoder.
    with model.open("rb") as f:
        header = struct.unpack("<12i", f.read(48))
    if (header[0] != 0x67676d6c or header[2] != 1500 or header[10] != 80 or
            (header[3], header[5]) not in ((384, 4), (512, 6), (768, 12))):
        raise ValueError("unsupported Whisper model dimensions")
    ports = (bundle / "ports.txt").read_text().split()
    count = 1500 * header[3]
    if (len(ports) != 6 or list(map(int, ports[1::2])) != [240000, count, count] or
            (bundle / "pos.f16").stat().st_size != count * 2):
        raise ValueError("encoder ports do not match GGML model")
    if (bundle / "encoder.idx").exists() and not (bundle / "model.bin").samefile(model):
        raise ValueError("native index points to a different checkpoint")


def check_variants(args, audio, out, candidate):
    """Untimed prefix and repeat checks against the same CPU binary."""
    counts = []
    worst = 0.
    for label, pcm in (("prefix", audio[:80000*4]), ("repeat", audio + bytes(16000*4) + audio)):
        for mode in ("cpu", candidate):
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("WHISPER_", "FREEANE_", "ANEFORGE_", "GGML_"))}
            if args.blas:
                env["GGML_BACKEND_PATH"] = str(args.blas.resolve(strict=True))
            if mode == "ffn":
                env["FREEANE_FFN"] = "1"
            if mode == "native":
                env["ANEFORGE_ENCODER"] = str(args.encoder.resolve(strict=True))
                env["ANEFORGE_DYLIB"] = str(args.dispatch.resolve(strict=True))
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
                    evidence = (r"FreeANE FFN: (1|3) completed submissions" if mode == "ffn"
                                else r"FreeANE native: [1-9]\d* device submissions")
                    if (not re.search(evidence, log)
                            or text != expected or not np.array_equal(a.argmax(1), ref.argmax(1))):
                        raise RuntimeError(f"{label} {mode} validation failed")
                    worst = max(worst, max(np.linalg.norm(a-ref, axis=1)/np.linalg.norm(ref, axis=1)))
    print(f"{candidate} extra clips: {sum(counts)} vectors, max NRMSE {worst:.4%}")
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aneforge", type=Path, help="ANEForge dispatch dylib for matched comparison")
    parser.add_argument("--dispatch", type=Path, help="FreeANE dispatch library for upstream whisper.cpp")
    parser.add_argument("--native", action="store_true", help="check dump-free device submissions and extra clips")
    parser.add_argument("--graph-index", type=Path, help="compare the generated macOS graph against --encoder")
    parser.add_argument("--graph-dispatch", type=Path, help="native library for --graph-index")
    parser.add_argument("--ffn", action="store_true", help="also test hybrid FFN fusion")
    for key in ("binary", "model", "audio", "encoder", "blas", "metal", "matmul"):
        parser.add_argument("--" + key, type=Path, required=key in ("binary", "model", "audio"))
    parser.add_argument("--strict", action="store_true", help="require all selected FreeANE fusion modes to pass")
    args = parser.parse_args()
    if args.graph_index or args.graph_dispatch:
        if not (args.graph_index and args.graph_dispatch and args.encoder and args.dispatch) or args.native:
            parser.error("graph comparison requires both graph flags and a full --encoder/--dispatch reference")
        validate_ports(args.model, args.graph_index)
    if args.native and (not args.dispatch or not args.encoder or args.aneforge):
        parser.error("--native requires --dispatch and --encoder, without --aneforge")
    if not args.encoder and (not args.ffn or args.aneforge):
        parser.error("provide --encoder for full fusion or --ffn for hybrid only")
    if args.dispatch and not args.encoder:
        parser.error("--dispatch requires --encoder")
    if args.dispatch or args.aneforge:
        validate_ports(args.model, args.encoder)
    with wave.open(str(args.audio)) as wav:
        if wav.getparams()[:4] != (1, 2, 16000, 176000):
            raise ValueError("expected whisper.cpp samples/jfk.wav")
        audio = (np.frombuffer(wav.readframes(176000), "<i2").astype("<f4") / 32768.).tobytes()
    out = Path(".ci/results")
    out.mkdir(parents=True, exist_ok=True)
    modes = {"cpu": args.blas}
    if args.encoder:
        modes["native" if args.native else "fused"] = args.blas
    if args.graph_index:
        modes["graph"] = args.blas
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
            if mode in ("fused", "native") and args.dispatch:
                env["ANEFORGE_ENCODER"] = str(args.encoder.resolve(strict=True))
                env["ANEFORGE_DYLIB"] = str(args.dispatch.resolve(strict=True))
            elif mode == "fused":
                env["FREEANE_ENCODER"] = str(args.encoder.resolve(strict=True))
            if mode == "ffn":
                env["FREEANE_FFN"] = "1"
            if mode == "graph":
                env["FREEANE_NATIVE_GRAPH"] = "1"
                env["ANEFORGE_ENCODER"] = str(args.graph_index.resolve(strict=True))
                env["ANEFORGE_DYLIB"] = str(args.graph_dispatch.resolve(strict=True))
            if mode == "aneforge":
                env["ANEFORGE_ENCODER"] = str(args.encoder.resolve(strict=True))
                env["ANEFORGE_DYLIB"] = str(args.aneforge.resolve(strict=True))
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace"
                p = subprocess.run([args.binary, args.model, "1" if mode == "metal" else "0",
                                    "7", trace], input=audio, env=env, capture_output=True, timeout=180)
                log = (p.stderr + p.stdout).decode(errors="replace")
                (out / f"{prefix}-{'native-' if args.native else ''}{mode}-{turn}.log").write_text(log)
                p.check_returncode()
                evidence = {"fused": "FreeANE fused encoder: 7 completed submissions",
                            "graph": "FreeANE native graph: 7 device submissions",
                            "ffn": r"FreeANE FFN: (7|21) completed submissions",
                            "aneforge": "aneforge: encoder ready",
                            "metal": r"using (MTL\d+|Metal) backend",
                            "matmul": r"FreeANE: [1-9]\d* device submissions"}
                if args.dispatch:
                    evidence["fused"] = "FreeANE dispatch: 7 completed submissions"
                evidence["native"] = r"FreeANE dispatch: 7 completed submissions\s+FreeANE native: [1-9]\d* device submissions"
                if mode in evidence and not re.search(evidence[mode], log):
                    raise RuntimeError(f"{mode} missing hardware evidence")
                if mode in ("cpu", "fused", "graph", "native", "aneforge", "ffn") and args.blas and "using BLAS backend" not in log:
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
                if mode in ("graph", "aneforge"):
                    print(mode, "identical to fused logits:", np.array_equal(a, fused))
                if not np.isfinite(a).all() or not np.array_equal(a.argmax(1), ref.argmax(1)):
                    raise RuntimeError(f"{mode} invalid logits or argmax mismatch")
                errors[mode].extend(np.linalg.norm(a-ref, axis=1) / np.linalg.norm(ref, axis=1))
    median = {k: statistics.median(t for t, _ in v) for k, v in times.items()}
    for k in sorted(times, key=median.get):
        print(f"{prefix} {k}: total {median[k]:.2f} ms, encode "
              f"{statistics.median(e for _, e in times[k]):.2f} ms, "
              f"{median['cpu']/median[k]:.2f}x CPU, max NRMSE {max(errors[k]):.4%}")
    for candidate in ("ffn", "native"):
        if candidate in errors:
            errors[candidate].append(check_variants(args, audio, out, candidate))
    failed = [m for m in ("fused", "graph", "ffn", "native") if m in errors and max(errors[m]) >= .005]
    if failed:
        print("FAILED numerical qualification:", ", ".join(failed))
        if args.strict:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
