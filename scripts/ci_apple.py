"""macOS-only comparison, after ci_bench.sh. Never replace the release plugin."""
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

from ci_hardware import plugins, prompt, results, run, smollm

APIS = ("Private", "CoreML", "CoreAI")
SHAPES = [f"{m}x{n}x{k}" for m in (32, 512)
          for n, k in ((576, 576), (1536, 576), (576, 1536))]


def median(samples):
    if len(samples) != 3 or not all(math.isfinite(x) and x > 0 for x in samples):
        raise RuntimeError(f"Invalid measurements: {samples}")
    return statistics.median(samples)


def record(rates, key, api, samples):
    value = median(samples)
    cv = statistics.stdev(samples) / statistics.mean(samples)
    rates[key][api] = value, cv
    if cv > 0.10:
        print(f"::warning::{api} {key}: CV {cv:.1%}; noisy samples {samples}", flush=True)


def compare(root):
    model = smollm()
    reference = (results / "smollm-cpu.out").read_text()
    if not reference.startswith(prompt) or not reference[len(prompt):].strip():
        raise RuntimeError("Missing CPU completion from ci_bench.sh")
    rates = {key: {} for key in [*SHAPES, "pp512", "tg128"]}
    plans = {}
    os.environ["APPLE_ASSETS"] = str(root)
    for api in APIS:
        print(f"Measuring {api}", flush=True)
        os.environ["APPLE_API"] = api
        private = api == "Private"
        directory = plugins if private else root / "bin"
        marker = r"FreeANE: ([1-9]\d*) device submissions" if private else rf"{api}: ([1-9]\d*) predictions"
        for shape in SHAPES:
            key = "prepared:" + shape
            out, log = run(root / "bin", f"{api}-{shape}", "private" if private else "public", key)
            if not private and not re.search(marker, log):
                raise RuntimeError(f"{api} did not run {shape}")
            if api == "CoreML":
                match = re.search(r"CoreML plan .*matmul: (\w+)", log)
                plans[shape] = match[1] if match else "unknown"
            record(rates, shape, api, [float(line.split()[1]) for line in out.splitlines()
                                       if line.startswith(key + " ")])
        out, log = run(directory, f"{api}-greedy", "llama-simple", "-m", model, "-n", "8", prompt, force=True)
        if out != reference or "decoded 8 tokens" not in log or not re.search(marker, log):
            raise RuntimeError(f"{api} greedy completion or execution mismatch")
        out, log = run(directory, f"{api}-inference", "llama-bench", "-m", model, "-dev", "FreeANE",
                       "-ngl", "99", "-fa", "1", "-p", "512", "-n", "128", "-t", "4", "-r", "3",
                       "-o", "json", "-v", force=True)
        rows = json.loads(out)
        # Each forced decode token visits seven projections in each of 30 layers.
        minimum_calls = 3 * 128 * 30 * 7
        if ([(r["n_prompt"], r["n_gen"]) for r in rows] != [(512, 0), (0, 128)] or
                max(map(int, re.findall(marker, log)), default=0) < minimum_calls):
            raise RuntimeError(f"{api} missing forced SmolLM2 projections")
        for key, row in zip(("pp512", "tg128"), rows):
            if (row["backends"] != "FreeANE" or row["devices"] != "FreeANE" or
                    row["n_threads"] != 4 or not row["flash_attn"] or row["n_gpu_layers"] != 99):
                raise RuntimeError(f"Unexpected placement: {row}")
            record(rates, key, api, row["samples_ts"])
    return rates, plans


def report(rates, plans):
    lines = ["### macOS · FP16 matmul API comparison", "",
             "Prepared plans, median of three trials. All paths matched CPU greedy text (8 tokens).",
             "Core ML labels show the compute plan preference. Core AI requests ANE. Actual public API placement is unverified.", ""]
    for latency, keys in ((True, SHAPES), (False, ["pp512", "tg128"])):
        title, unit = ("M×N×K", "µs/call") if latency else ("SmolLM2-135M F16 · forced offload", "tokens/s")
        lines += [f"| {title} | API | {unit} | CV | Speed vs private |", "|---|---|---:|---:|---:|"]
        for key in keys:
            baseline = rates[key]["Private"][0]
            ranked = sorted(rates[key].items(), key=lambda p: p[1][0], reverse=not latency)
            for i, (api, (value, cv)) in enumerate(ranked):
                speed = baseline/value if latency else value/baseline
                spread = f"{cv:.1%}" + (" ⚠" if cv > 0.10 else "")
                label = f"CoreML ({plans[key]} plan)" if latency and api == "CoreML" else api
                lines.append(f"| {key if not i else ''} | {label} | {value:,.2f} | {spread} | {speed:.3f}× |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (results / "apple-api.md").write_text(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            print(text, file=f)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=results.parent) as tmp:
        subprocess.run(["uv", "run", "--no-project", "--python", "3.12", "--with", "coreai-torch==0.4.4",
                        "--with", "coremltools==9.0", "--with", "torch==2.13.0",
                        "python", "scripts/apple/export.py", tmp], check=True)
        subprocess.run(["bash", "scripts/apple/build.sh", tmp], check=True)
        report(*compare(Path(tmp)))
