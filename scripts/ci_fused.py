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

LIMIT = 0.005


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


def histories(log, rows):
    result = []
    for line in re.findall(r"^history (.*)$", log, re.M):
        length, *ids = map(int, line.split())
        if length != len(ids):
            raise RuntimeError("malformed token history")
        result.append(ids)
    if len(result) != rows:
        raise RuntimeError("missing decoder histories; rebuild fused-bench")
    return result


def compare_logits(a, ref, history, context):
    if a.shape != ref.shape or history != context:
        raise RuntimeError("decoder history or shape mismatch")
    if not np.isfinite(a).all() or not np.isfinite(ref).all():
        raise RuntimeError("nonfinite logits")
    if not np.array_equal(a.argmax(1), ref.argmax(1)):
        raise RuntimeError("raw argmax mismatch")
    scale = np.linalg.norm(ref, axis=1)
    if not np.all(scale > 0):
        raise RuntimeError("invalid reference norm")
    relative = np.linalg.norm(a-ref, axis=1) / scale
    if not np.isfinite(relative).all():
        raise RuntimeError("invalid relative error")
    return relative


def graph_env(args, mode, env):
    if mode == "graph":
        env["FREEANE_NATIVE_GRAPH"] = "1"
        env["ANEFORGE_ENCODER"] = str(args.graph_index.resolve(strict=True))
        env["ANEFORGE_DYLIB"] = str(args.graph_dispatch.resolve(strict=True))
    elif mode in ("native", "selective", "attention", "blocks", "blocks-all-ffn", "blocks-ffn1", "blocks-ffn3", "blocks-ffn-only0", "registers", "reference"):
        env["ANEFORGE_ENCODER"] = str(args.encoder.resolve(strict=True))
        env["ANEFORGE_DYLIB"] = str(args.dispatch.resolve(strict=True))
        if mode == "registers" and getattr(args, "chain_head", False):
            env["FREEANE_H13G_CHAIN_HEAD"] = "1"
            env["FREEANE_H13G_CHAIN_HEAD_CONFIRM"] = "1"
        if mode == "registers" and getattr(args, "register_component", None):
            env["FREEANE_NATIVE_GRAPH"] = "register-" + args.register_component
        elif mode in ("selective", "attention", "blocks", "blocks-all-ffn", "blocks-ffn1", "blocks-ffn3", "blocks-ffn-only0", "registers"):
            env["FREEANE_NATIVE_GRAPH"] = mode
        elif mode == "reference":
            env["FREEANE_NATIVE_GRAPH"] = "1"
        elif mode == "native" and getattr(args, "host_attention", False):
            env["FREEANE_NATIVE_GRAPH"] = "0"


def within_budget(candidate, reference):
    # Require both whisper_full wall time and whisper.cpp's encoder timer.
    return all(statistics.median(row[i] for row in candidate) <=
               1.05 * statistics.median(row[i] for row in reference) for i in (0, 1))


def check_attention(log, layers, runs, ffn=False, component=None, chain_head=False, ffn_count=None):
    if component == "projections":
        if (chain_head or "FreeANE attention:" in log or "FreeANE segment FFN:" in log or
                not re.search(rf"^FreeANE projections: {layers*runs} completed blocks$", log, re.M)):
            raise RuntimeError("unexpected projection execution")
        return
    ffn_only = component in ("ffn", "only2", "only3", "split")
    if ffn_only and "FreeANE attention:" in log:
        raise RuntimeError("unexpected device attention execution")
    split_start = {"hybrid-split": 1, "late-split": 2, "last-split": 3, "late-attn-split": 2}.get(component)
    if (component == "attention" or (split_start and component != "late-attn-split")) and "FreeANE segment FFN:" in log:
        raise RuntimeError("unexpected device FFN execution")
    attention_blocks = layers - (component == "hybrid") if component != "first" else 1
    if split_start:
        attention_blocks = layers - split_start
    if component in ("hybrid-ffn1", "hybrid-ffn0"):
        attention_blocks = layers - 1
    if chain_head and len(set(re.findall(r"^FreeANE chained head: layer=(\d+) tasks=69$", log, re.M))) != attention_blocks:
        raise RuntimeError("missing chained head programs")
    if not ffn_only and not re.search(rf"^FreeANE attention: {attention_blocks*runs} completed blocks$", log, re.M):
        raise RuntimeError("incomplete device attention execution")
    ffn_blocks = {"only2": 1, "only3": 1, "hybrid-ffn1": layers - 1, "hybrid-ffn0": layers,
                  "all-ffn1": layers - 1, "all-ffn0": layers}.get(component, ffn_count if ffn_count is not None else layers - 2)
    if ffn and not split_start and component not in ("attention", "first") and not re.search(rf"^FreeANE segment FFN: {ffn_blocks*runs} completed blocks$", log, re.M):
        raise RuntimeError("incomplete device FFN execution")


def check_variants(args, audio, out, candidate):
    """Untimed prefix and repeat checks against the same CPU binary."""
    counts = []
    worst = 0.
    clips = [("prefix", audio[:80000*4]), ("repeat", audio + bytes(16000*4) + audio)]
    for i, path in enumerate(args.clip):
        with wave.open(str(path)) as wav:
            if wav.getparams()[:3] != (1, 2, 16000) or not 0 < wav.getnframes() <= 480000:
                raise ValueError("expected mono 16 kHz PCM16 WAV up to 30 seconds")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("<f4") / 32768.
            clips.append((f"clip{i}", pcm.tobytes()))
    for label, pcm in clips:
        for mode in ("cpu", candidate):
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("WHISPER_", "FREEANE_", "ANEFORGE_", "GGML_"))}
            if args.blas:
                env["GGML_BACKEND_PATH"] = str(args.blas.resolve(strict=True))
            if mode == "ffn":
                env["FREEANE_FFN"] = "1"
            graph_env(args, mode, env)
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace"
                p = subprocess.run([args.binary, args.model, "0", "1", trace], input=pcm,
                                   capture_output=True, env=env, timeout=180, check=True)
                log = (p.stderr+p.stdout).decode()
                (out / f"{args.prefix}-{mode}-{label}.log").write_text(log)
                text = re.search(r"^run [\d.]+ (.*)$", log, re.M)[1]
                v = int(re.search(r"vocab (\d+)", log)[1])
                a = np.fromfile(trace, "<f4").reshape(-1, v).astype(float)
                if not len(a) or (args.blas and "using BLAS backend" not in log):
                    raise RuntimeError("empty trace or missing BLAS backend")
                history = histories(log, len(a))
                if mode == "cpu":
                    ref, expected, context = a, text, history
                    counts.append(len(a))
                else:
                    if mode in ("attention", "blocks", "blocks-all-ffn", "blocks-ffn1", "blocks-ffn3", "blocks-ffn-only0", "registers"):
                        check_attention(log, args.layers, 1, mode != "attention", args.register_component, args.chain_head,
                                        {"blocks-all-ffn": args.layers, "blocks-ffn1": args.layers - 1,
                                         "blocks-ffn3": 1, "blocks-ffn-only0": 1}.get(mode))
                    evidence = {"ffn": r"FreeANE FFN: (1|3) completed submissions",
                                "attention": r"FreeANE native: [1-9]\d* device submissions",
                                "blocks": r"FreeANE native: [1-9]\d* device submissions",
                                "blocks-all-ffn": r"FreeANE native: [1-9]\d* device submissions",
                                "blocks-ffn1": r"FreeANE native: [1-9]\d* device submissions",
                                "blocks-ffn-only0": r"FreeANE native: [1-9]\d* device submissions",
                                "blocks-ffn3": r"FreeANE native: [1-9]\d* device submissions",
                                "registers": r"FreeANE native: [1-9]\d* device submissions",
                                "native": r"FreeANE native: [1-9]\d* device submissions"}.get(
                                    mode, "FreeANE native graph: 1 device submissions")
                    if (not re.search(evidence, log)
                            or (mode != "ffn" and "FreeANE dispatch: 1 completed submissions" not in log)
                            or (mode == "selective" and "FreeANE selective graph loaded" not in log)
                            or text != expected):
                        raise RuntimeError(f"{label} {mode} validation failed")
                    errors = compare_logits(a, ref, history, context)
                    print(f"{mode} {label}: {len(a)} rows, max {max(errors):.4%}, failed {sum(errors >= LIMIT)}")
                    worst = max(worst, max(errors))
    print(f"{candidate} extra clips: {sum(counts)} vectors, max NRMSE {worst:.4%}")
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aneforge", type=Path, help="ANEForge dispatch dylib for matched comparison")
    parser.add_argument("--dispatch", type=Path, help="FreeANE dispatch library for upstream whisper.cpp")
    native = parser.add_mutually_exclusive_group()
    native.add_argument("--native", action="store_true", help="check dump-free device submissions and extra clips")
    native.add_argument("--selective", action="store_true", help="test the experimental macOS selective native graph")
    native.add_argument("--attention", action="store_true", help="test per-block macOS device attention")
    native.add_argument("--blocks", action="store_true", help="test macOS device attention and late FFN segments")
    native.add_argument("--blocks-all-ffn", action="store_true", help="opt-in experiment: macOS device attention and FFN segments for all blocks")
    native.add_argument("--blocks-ffn1", action="store_true", help="diagnostic: FFN segments from block 1, host FFN block 0")
    native.add_argument("--blocks-ffn3", action="store_true", help="diagnostic: FFN segment only block 3, host FFN blocks 0-2")
    native.add_argument("--blocks-ffn-only0", action="store_true", help="diagnostic: FFN segment only block 0, host FFN blocks 1-3")
    native.add_argument("--registers", action="store_true", help="test T8103 register attention and late FFNs")
    parser.add_argument("--chain-head", action="store_true", help="DISABLED: experimental T8103 three-tile head submission (69-task ERANGE wedges the driver)")
    parser.add_argument("--register-component", choices=("attention", "ffn", "only2", "only3", "split",
                        "hybrid-split", "late-split", "last-split", "projections", "hybrid", "first",
                        "late-attn-split",
                        "hybrid-ffn1", "hybrid-ffn0", "all-ffn1", "all-ffn0"),
                        help="select isolated segments or Tiny hybrid with --registers")
    parser.add_argument("--parity", action="store_true", help="require native candidate within 5%% of generated graph")
    parser.add_argument("--clip", action="append", type=Path, default=[], help="extra untimed validation WAV")
    parser.add_argument("--graph-index", type=Path, help="compare the generated macOS graph against --encoder")
    parser.add_argument("--graph-dispatch", type=Path, help="native library for --graph-index")
    parser.add_argument("--ffn", action="store_true", help="also test hybrid FFN fusion")
    for key in ("binary", "model", "audio", "encoder", "blas", "metal", "matmul"):
        parser.add_argument("--" + key, type=Path, required=key in ("binary", "model", "audio"))
    parser.add_argument("--strict", action="store_true", help="require all selected FreeANE fusion modes to pass")
    parser.add_argument("--host-attention", action="store_true", help="force host attention with --native, including on M1 macOS")
    args = parser.parse_args()
    # Hard-disabled until offline investigation determines whether the
    # chained-head ERANGE fix belongs in FreeANE's bank allocation
    # (banks 6/7, 3x tile size) or in the driver (iommu_map_sgtable).
    # The double confirmation alone did not prevent a wedge. The only
    # exception is a single diagnostic attempt via
    # scripts/chained-head-capture.sh, which requires a passing
    # baseline gate and a pre/post dmesg capture.
    if args.chain_head and os.environ.get("FREEANE_CHAIN_HEAD_DIAGNOSTIC") != "1":
        parser.error("--chain-head is disabled until the chained-head ERANGE root cause is identified offline")
    if args.register_component and not args.registers:
        parser.error("--register-component requires --registers")
    if args.host_attention and not args.native:
        parser.error("--host-attention requires --native")
    native_mode = next((m for m in ("native", "selective", "attention", "blocks", "blocks-all-ffn", "blocks-ffn1", "blocks-ffn3", "blocks-ffn-only0", "registers") if getattr(args, m.replace("-", "_"))), None)
    if args.registers and args.parity:
        parser.error("--parity requires the macOS graph reference")
    args.native = native_mode is not None
    if args.parity and not args.native:
        parser.error("--parity requires --selective, --attention, --blocks or --native")
    if args.clip and not (args.native or args.graph_index or args.ffn):
        parser.error("--clip requires a native mode, --graph-index or --ffn")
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
    if args.attention or args.blocks or args.blocks_all_ffn or args.blocks_ffn1 or args.blocks_ffn3 or args.blocks_ffn_only0 or args.registers:
        with args.model.open("rb") as f:
            args.layers = struct.unpack("<12i", f.read(48))[5]
    with wave.open(str(args.audio)) as wav:
        if wav.getparams()[:4] != (1, 2, 16000, 176000):
            raise ValueError("expected whisper.cpp samples/jfk.wav")
        audio = (np.frombuffer(wav.readframes(176000), "<i2").astype("<f4") / 32768.).tobytes()
    out = Path(".ci/results")
    out.mkdir(parents=True, exist_ok=True)
    modes = {"cpu": args.blas}
    if args.encoder:
        modes[native_mode if args.native else "fused"] = args.blas
    if args.parity:
        modes["reference"] = args.blas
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
    args.prefix = prefix = args.model.stem + (f"-{args.register_component}" if args.register_component else "")
    if args.chain_head:
        args.prefix = prefix = prefix + "-chain-head"
    count = 10 if args.parity else 7
    for turn in (1, -1):
        for mode in list(modes)[::turn]:
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("WHISPER_", "FREEANE_", "ANEFORGE_", "GGML_"))}
            if modes[mode]:
                env["GGML_BACKEND_PATH"] = str(modes[mode].resolve(strict=True))
            graph_env(args, mode, env)
            if mode == "fused" and args.dispatch:
                env["ANEFORGE_ENCODER"] = str(args.encoder.resolve(strict=True))
                env["ANEFORGE_DYLIB"] = str(args.dispatch.resolve(strict=True))
            elif mode == "fused":
                env["FREEANE_ENCODER"] = str(args.encoder.resolve(strict=True))
            if mode == "ffn":
                env["FREEANE_FFN"] = "1"
            if mode == "aneforge":
                env["ANEFORGE_ENCODER"] = str(args.encoder.resolve(strict=True))
                env["ANEFORGE_DYLIB"] = str(args.aneforge.resolve(strict=True))
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace"
                p = subprocess.run([args.binary, args.model, "1" if mode == "metal" else "0",
                                    str(count), trace], input=audio, env=env, capture_output=True, timeout=180)
                log = (p.stderr + p.stdout).decode(errors="replace")
                (out / f"{prefix}-{'native-' if args.native else ''}{mode}-{turn}.log").write_text(log)
                p.check_returncode()
                evidence = {"fused": "FreeANE fused encoder: 7 completed submissions",
                             "graph": f"FreeANE native graph: {count} device submissions",
                             "ffn": rf"FreeANE FFN: ({count}|{3*count}) completed submissions",
                            "aneforge": "aneforge: encoder ready",
                            "metal": r"using (MTL\d+|Metal) backend",
                            "matmul": r"FreeANE: [1-9]\d* device submissions"}
                if args.dispatch:
                    evidence["fused"] = "FreeANE dispatch: 7 completed submissions"
                evidence["native"] = rf"FreeANE dispatch: {count} completed submissions\s+FreeANE native: [1-9]\d* device submissions"
                evidence["registers"] = evidence["blocks-ffn-only0"] = evidence["blocks-ffn3"] = evidence["blocks-ffn1"] = evidence["blocks-all-ffn"] = evidence["blocks"] = evidence["attention"] = evidence["native"]
                if mode in ("attention", "blocks", "blocks-all-ffn", "blocks-ffn1", "blocks-ffn3", "blocks-ffn-only0", "registers"):
                    check_attention(log, args.layers, count, mode != "attention", args.register_component, args.chain_head,
                                    {"blocks-all-ffn": args.layers, "blocks-ffn1": args.layers - 1,
                                     "blocks-ffn3": 1, "blocks-ffn-only0": 1}.get(mode))
                evidence["reference"] = evidence["selective"] = evidence["graph"]
                if mode in ("graph", "selective", "reference") and (f"FreeANE dispatch: {count} completed submissions" not in log or
                        (mode == "selective" and "FreeANE selective graph loaded" not in log)):
                    raise RuntimeError(f"{mode} missing graph dispatch")
                if mode in evidence and not re.search(evidence[mode], log):
                    raise RuntimeError(f"{mode} missing hardware evidence")
                if mode not in ("metal", "matmul") and args.blas and "using BLAS backend" not in log:
                    raise RuntimeError("BLAS missing")
                runs = re.findall(r"^run ([\d.]+) (.*)$", log, re.M)
                enc = re.findall(r"encode time =\s+([\d.]+)", log)
                if len(runs) != count or len(enc) != count or any(
                        " ".join(re.findall(r"\w+", text.lower())) != WORDS for _, text in runs):
                    raise RuntimeError(f"{mode} transcript or timings failed")
                times[mode].extend((float(t), float(e)) for (t, _), e in zip(runs[2:], enc[2:]))
                init, vocab = re.search(r"init ([\d.]+) vocab (\d+)", log).groups()
                print(prefix, mode, "init ms", init, flush=True)
                a = np.fromfile(trace, "<f4").reshape(-1, int(vocab)).astype(float)
                if len(a) < 20 or (args.model.name in ("ggml-tiny.en.bin", "ggml-base.en.bin") and len(a) != 25):
                    raise RuntimeError("incomplete logit trace")
                history = histories(log, len(a))
                if mode == "cpu" and turn == 1:
                    ref, context, transcript = a, history, runs[0][1]
                if any(text != transcript for _, text in runs):
                    raise RuntimeError(f"{mode} transcript mismatch")
                if mode == "fused" and turn == 1:
                    fused = a
                if mode in ("graph", "aneforge"):
                    print(mode, "identical to fused logits:", np.array_equal(a, fused))
                relative = compare_logits(a, ref, history, context)
                if turn == 1:
                    print(f"{mode} JFK: {len(a)} rows, failed {sum(relative >= LIMIT)}")
                errors[mode].extend(relative)
    median = {k: statistics.median(t for t, _ in v) for k, v in times.items()}
    for k in sorted(times, key=median.get):
        print(f"{prefix} {k}: total {median[k]:.2f} ms, encode "
              f"{statistics.median(e for _, e in times[k]):.2f} ms, "
              f"{median['cpu']/median[k]:.2f}x CPU, max NRMSE {max(errors[k]):.4%}")
    for candidate in ("ffn", "native", "graph", "selective", "attention", "blocks", "blocks-all-ffn", "blocks-ffn1", "blocks-ffn3", "blocks-ffn-only0", "registers"):
        if candidate in errors:
            errors[candidate].append(check_variants(args, audio, out, candidate))
    failed = [m for m in ("fused", "graph", "ffn", "native", "selective", "attention", "blocks", "blocks-all-ffn", "blocks-ffn1", "blocks-ffn3", "blocks-ffn-only0", "registers")
              if m in errors and max(errors[m]) >= LIMIT]
    if failed:
        print("FAILED numerical qualification:", ", ".join(failed))
    if args.parity:
        if not within_budget(times[native_mode], times["reference"]):
            print("FAILED 5% wall/encode budget:", native_mode)
            raise SystemExit(1)
    if failed and (args.strict or args.parity):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
