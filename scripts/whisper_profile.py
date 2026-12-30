#!/usr/bin/env python3
"""Export paired ci_fused --native --host-attention logs, in milliseconds."""
import argparse
import csv
import math
import re
import statistics
from collections import Counter
from pathlib import Path


def parse(path):
    text = path.read_text()
    wall = [float(x) for x in re.findall(r"^run ([\d.]+) ", text, re.M)]
    submissions = re.search(r"FreeANE native: (\d+) device submissions", text)
    if len(wall) != 7 or not submissions or "FreeANE dispatch: 7 completed submissions" not in text:
        raise ValueError(f"{path}: expected seven completed native runs")
    rows = []
    row = Counter()
    for line in text.splitlines():
        tag = line.partition(" ")[0]
        if tag == "WhisperRegister":
            fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
            kind = re.search(r"kind=(\w+)", line).group(1)
            row[f"reg_{kind}_blocks"] += 1
            for k, v in fields.items():
                if k not in ("layer", "d", "kind", "tiles"):
                    row[f"reg_{kind}_{k}"] += float(v)
        if tag in ("WhisperLinear", "WhisperNorm", "WhisperTiles", "Whisper", "KDM"):
            fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
            if tag == "WhisperLinear":
                row["projections"] += 1
                shape = "x".join(fields[k] for k in ("m", "k", "n"))
                row["linear_"+shape] += float(fields["projection"])
            for k, v in fields.items():
                if k.lower() not in ("m", "k", "n"):
                    row[("kdm_" if tag == "KDM" else "") + k] += float(v)
        match = re.search(r"whisper_print_timings:\s+(\w+) time\s*=\s*([\d.]+) ms", line)
        if match and match[1] not in ("load", "total"):
            row[match[1]] = float(match[2])
        if match and match[1] == "total":
            layers = (row["projections"]-2)/4
            if layers not in (4, 6, 12) or not all(row[k] > 0 for k in
                    ("host_attention_ms", "body_ms", "encode", "norm", "softmax_avg", "gelu")):
                raise ValueError(f"{path}: missing profiled host stages")
            row["wall"] = wall[len(rows)]
            row["outside_body"] = row["encode"] - row["body_ms"]
            row["outside_encode"] = row["wall"] - row["encode"]
            row["body_other"] = row["body_ms"] - sum(row[k] for k in
                ("projection", "host_attention_ms", "gelu", "bias_residual", "norm"))
            rows.append(dict(row))
            row = Counter()
    if len(rows) != 7 or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError(f"{path}: incomplete timings")
    if "kdm_submits" in rows[0] and sum(r["kdm_submits"] for r in rows) != int(submissions[1]):
        raise ValueError(f"{path}: submission count mismatch")
    return rows


def parse_register(path):
    """Parse one register/hybrid ci_fused turn into per-window rows.

    Unlike parse(), this does not require host attention, softmax or GELU
    stages: register blocks report WhisperRegister lines instead.
    """
    text = path.read_text()
    wall = [float(x) for x in re.findall(r"^run ([\d.]+) ", text, re.M)]
    submissions = re.search(r"FreeANE native: (\d+) device submissions", text)
    if len(wall) != 7 or not submissions or "FreeANE dispatch: 7 completed submissions" not in text:
        raise ValueError(f"{path}: expected seven completed register runs")
    rows = []
    row = Counter()
    for line in text.splitlines():
        tag = line.partition(" ")[0]
        if tag == "WhisperRegister":
            fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
            kind = re.search(r"kind=(\w+)", line).group(1)
            row[f"reg_{kind}_blocks"] += 1
            for k, v in fields.items():
                if k not in ("layer", "d", "kind", "tiles"):
                    row[f"reg_{kind}_{k}"] += float(v)
        elif tag == "WhisperLinear":
            fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
            shape = "x".join(fields[k] for k in ("m", "k", "n"))
            ms = float(fields["projection"])
            row["linear_"+shape] += ms
            row["projection"] += ms
            row["projections"] += 1
            for name in ("gelu", "bias_residual"):
                if name in fields:
                    row[name] += float(fields[name])
            if float(fields["k"]) == float(fields["n"]) or float(fields["n"]) == 3*float(fields["k"]):
                # Tiny host attention QKV and output projections.
                row["host_attention_linear"] += ms + float(fields.get("bias_residual", 0))
        elif tag in ("Whisper", "WhisperNorm", "WhisperTiles"):
            for k, v in dict(re.findall(r"(\w+)=([\d.]+)", line)).items():
                row[k] += float(v)
        elif tag == "WhisperCrossKV":
            for k, v in dict(re.findall(r"(\w+)=([\d.]+)", line)).items():
                row[f"cross_{k}"] += float(v)
        match = re.search(r"whisper_print_timings:\s+(\w+) time\s*=\s*([\d.]+) ms", line)
        if match and match[1] != "total":
            row[match[1]] = float(match[2])
        if match and match[1] == "total":
            if not row.get("body_ms") or not (row.get("reg_attention_blocks") or row.get("reg_ffn_blocks")):
                raise ValueError(f"{path}: missing register stage times")
            row["attention_total"] = (row["host_attention_ms"] + row["register_attention_ms"]
                                      + row["host_attention_linear"])
            row["body_other"] = row["body_ms"] - sum(row[k] for k in
                ("host_attention_ms", "register_attention_ms", "register_ffn_ms",
                 "projection", "gelu", "bias_residual", "norm"))
            row["wall"] = wall[len(rows)]
            row["outside_body"] = row["encode"] - row["body_ms"]
            row["outside_encode"] = row["wall"] - row["encode"]
            rows.append(dict(row))
            row = Counter()
    if len(rows) != 7 or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError(f"{path}: incomplete register timings")
    return rows


def parse_blocks(path, all_ffn=False):
    """Parse paired macOS --blocks ci_fused logs into per-window rows.

    Blocks fuse attention in every layer and FFN in layers >= 2, so host
    attention, softmax, QK and AV stages are absent; instead the Apple
    segment times (apple_attention_ms/apple_ffn_ms) and the remaining
    host projections (convolutions and FFN blocks 0-1) are required.
    With --blocks-all-ffn only the two convolutions remain host
    projections, and host bias/residual work disappears.
    """
    text = path.read_text()
    wall = [float(x) for x in re.findall(r"^run ([\d.]+) ", text, re.M)]
    submissions = re.search(r"FreeANE native: (\d+) device submissions", text)
    if len(wall) != 7 or not submissions or "FreeANE dispatch: 7 completed submissions" not in text:
        raise ValueError(f"{path}: expected seven completed blocks runs")
    rows = []
    row = Counter()
    for line in text.splitlines():
        tag = line.partition(" ")[0]
        if tag == "WhisperLinear":
            fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
            row["projections"] += 1
            shape = "x".join(fields[k] for k in ("m", "k", "n"))
            row["linear_"+shape] += float(fields["projection"])
            for k, v in fields.items():
                if k.lower() not in ("m", "k", "n"):
                    row[k] += float(v)
        elif tag in ("WhisperNorm", "Whisper"):
            for k, v in dict(re.findall(r"(\w+)=([\d.]+)", line)).items():
                row[k] += float(v)
        match = re.search(r"whisper_print_timings:\s+(\w+) time\s*=\s*([\d.]+) ms", line)
        if match and match[1] != "total":
            row[match[1]] = float(match[2])
        if match and match[1] == "total":
            required = ("encode", "gelu", "norm") if all_ffn else ("encode", "gelu", "bias_residual", "norm")
            if not row.get("body_ms") or not row.get("apple_attention_ms") or not row.get("apple_ffn_ms") or row["projections"] < (2 if all_ffn else 6) or not all(
                    row[k] > 0 for k in required):
                raise ValueError(f"{path}: missing profiled blocks stages")
            row["wall"] = wall[len(rows)]
            row["outside_body"] = row["encode"] - row["body_ms"]
            row["outside_encode"] = row["wall"] - row["encode"]
            row["body_other"] = row["body_ms"] - sum(row[k] for k in
                ("projection", "apple_attention_ms", "apple_ffn_ms", "gelu", "bias_residual", "norm"))
            rows.append(dict(row))
            row = Counter()
    if len(rows) != 7 or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError(f"{path}: incomplete blocks timings")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs=2, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--register", action="store_true",
                        help="parse register/hybrid logs instead of host-attention logs")
    parser.add_argument("--blocks", action="store_true",
                        help="parse macOS --blocks logs instead of host-attention logs")
    parser.add_argument("--blocks-all-ffn", action="store_true",
                        help="parse macOS --blocks-all-ffn logs (all FFN segments)")
    args = parser.parse_args()
    if args.register and (args.blocks or args.blocks_all_ffn):
        parser.error("--register and --blocks are mutually exclusive")
    if args.blocks and args.blocks_all_ffn:
        parser.error("--blocks and --blocks-all-ffn are mutually exclusive")
    runs = [(parse_blocks(p, args.blocks_all_ffn) if args.blocks or args.blocks_all_ffn else parse_register(p) if args.register else parse(p)) for p in args.logs]
    keys = sorted(runs[0][0])
    if keys != sorted(runs[1][0]) or args.logs[0].samefile(args.logs[1]):
        parser.error("expected distinct rounds with matching fields")
    with args.csv.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["round", "window", "warmup", *keys])
        for i, group in enumerate(runs, 1):
            for j, row in enumerate(group):
                writer.writerow([i, j+1, int(j < 2), *(round(row[k], 5) for k in keys)])
    print(f"{'stage':32} median      p90")
    for k in keys:
        xs = sorted(r[k] for group in runs for r in group[2:])
        print(f"{k:32} {statistics.median(xs):7.3f}  {xs[math.ceil(.9*len(xs))-1]:7.3f}")


if __name__ == "__main__":
    main()
