"""Opt-in Asahi prompt lookup probe for the llama.cpp hardware CI build."""
import argparse
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


def measure(backend, width, out):
    env = dict(os.environ, FREEANE_FORCE_MATMUL="0")
    if backend == "FreeANE":
        gate = subprocess.check_output(["build/chain_probe", "1", "--submit"], text=True,
                                       env=dict(env, FREEANE_CHAIN_SUBMIT_CONFIRM="1"))
        print(gate.strip(), file=sys.stderr, flush=True)
        if not gate.rstrip().endswith("output: 0 bad of 18432"):
            raise RuntimeError("failed baseline")
        env["FREEANE_SPEC_GATED"] = "1"
    prefix = out / f"{backend}-{width}"
    log = prefix.with_suffix(".log")
    with log.open("w") as error:
        data = subprocess.check_output([
            "taskset", "-c", "4-7", ".ci/spec-lookup", Path(".ci/dl/bin").resolve(),
            Path.home()/".cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf",
            backend, str(width)], env=env, text=True, stderr=error)
    prefix.with_suffix(".csv").write_text(data)
    text = log.read_text()
    # The plugin can print the same device counter on multiple backend teardowns.
    count = max(map(int, re.findall(r"FreeANE: (\d+) device submissions", text)), default=0)
    if (count > 0) != (backend == "FreeANE") or re.search(r"ioctl.*fail|submit.*fail|FreeANE: .*failed", text, re.I):
        raise RuntimeError(f"check {log} before further submissions")
    records = list(csv.reader(data.splitlines()))
    if len(records) != 30:
        raise ValueError("expected five paired passes over three prompts")
    return records, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", required=True)
    parser.parse_args()
    out = Path(".ci/results/spec-paired")
    out.mkdir(parents=True, exist_ok=True)
    print("backend,prompt,width,calls,batched,proposed,accepted,greedy_tps,lookup_tps,median_paired_speedup,matching_pairs,cpu_matches,max_logged_submissions")
    reference = {}
    for backend in ("CPU", "FreeANE"):
        for width in ((8,) if backend == "CPU" else (8, 2, 4, 16, 32)):
            records, count = measure(backend, width, out)
            for i, prompt in enumerate(("printing", "python", "repeat")):
                def select(w):
                    return [r for r in records if int(r[1]) == i and int(r[0]) > 0 and int(r[2]) == w]
                base, rows = select(1), select(width)
                if any([int(r[0]) for r in group] != [1, 2, 3, 4] for group in (base, rows)):
                    raise ValueError("incomplete pairs")
                if any(len(r[8].split()) != 65 for r in base + rows):
                    raise ValueError("incomplete token trace")
                ref = reference.setdefault(prompt, base[0][8])
                matches = sum(a[8] == b[8] for a, b in zip(base, rows))
                cpu_matches = sum(r[8] == ref for r in rows)
                speedup = statistics.median(float(a[7])/float(b[7]) for a, b in zip(base, rows))
                rates = [round(64000/statistics.median(float(r[7]) for r in group), 2) for group in (base, rows)]
                stats = [statistics.median(int(r[j]) for r in rows) for j in range(3, 7)]
                print(backend, prompt, width, *stats, *rates, round(speedup, 4),
                      matches, cpu_matches, count, sep=",", flush=True)


if __name__ == "__main__":
    main()
