"""Compare prepared matmul latency against a reviewed runner-local baseline."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics


def medians(lines):
    samples = {f"{m}x{n}x{k}": [] for m in (32, 512)
               for n, k in ((576, 576), (1536, 576), (576, 1536))}
    for line in lines:
        shape, value = line.split()
        us = float(value)
        if shape not in samples or not math.isfinite(us) or us <= 0:
            raise ValueError(f"Invalid benchmark row: {line}")
        samples[shape].append(us)
    if any(len(values) != 3 for values in samples.values()):
        raise ValueError("Expected three trials per shape")
    return {shape: statistics.median(values) for shape, values in samples.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    lines = args.samples.read_text().splitlines()
    current = medians(lines)
    host = [platform.system(), platform.machine(), platform.release(),
            os.getenv("RUNNER_NAME", platform.node())]
    if args.candidate:
        args.candidate.write_text(json.dumps(dict(host=host, trials=lines,
                                                  revision=os.getenv("GITHUB_SHA")), indent=2))
        return
    if not args.baseline.exists():
        raise SystemExit("Missing performance baseline; dispatch build with save_baseline")
    baseline = json.loads(args.baseline.read_text())
    if baseline["host"] != host:
        raise SystemExit(f"Runner or kernel changed: {baseline['host']} -> {host}")
    previous = medians(baseline["trials"])
    failed = False
    for shape, us in current.items():
        base = previous[shape]
        print(f"{shape}: {us:.2f} us vs {base:.2f} us ({us/base-1:+.1%})")
        failed |= us > base * 1.10
    if failed:
        raise SystemExit("Prepared matmul latency regression exceeded 10%")


if __name__ == "__main__":
    main()
