"""Physical ANE integration tests. Invoked by ci_llamacpp.sh after the build."""
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from decimal import Decimal
from pathlib import Path

results = Path(".ci/results").resolve()
plugins = Path(".ci/dl/bin").resolve()
linux = platform.system() == "Linux"
gpu = "Vulkan" if linux else "Metal"
pin = ["taskset", "-c", "4-7"] if linux else []
prompt = ("The history of the printing press begins with movable type in East Asia. "
          "By the fifteenth century, metal type and oil-based ink made books cheap enough for ordinary")


def run(directory, name, *args, force=False):
    log = results / (name + ".log")
    env = dict(os.environ, FREEANE_FORCE_MATMUL=policy, OMP_WAIT_POLICY="PASSIVE")
    env.pop("LLAMA_FREEANE_DECODE_QKV", None)
    if qkv:
        env["LLAMA_FREEANE_DECODE_QKV"] = "1"
    with log.open("w") as stderr:
        proc = subprocess.run([*pin, directory / args[0], *args[1:]], cwd=directory,
                              stdout=subprocess.PIPE, stderr=stderr, text=True, check=False,
                              env={**os.environ, "FREEANE_FORCE_MATMUL": "1" if force else "0"})
    (results / (name + ".out")).write_text(proc.stdout)
    messages = log.read_text()
    if proc.returncode:
        raise RuntimeError(f"{name} exited {proc.returncode}: {messages[-1500:]}")
    return proc.stdout, messages


def check_ops(mode):
    out, log = run(Path(f".ci/{mode}/bin").resolve(), mode, "test-backend-ops", "test", "-b", "FreeANE", "-o", "MUL_MAT", force=True)
    report = out + log
    cases = re.findall(r"MUL_MAT\(type_a=(\w+),.*OK", report)
    if len(cases) < 116 or set(cases) != {"f16"}:
        raise RuntimeError(f"{mode}: unexpected MUL_MAT coverage: {cases}")
    if not re.search(r"Backend FreeANE:.*OK", report) or not re.search(r"FreeANE: [1-9]\d* device submissions", report):
        raise RuntimeError(f"{mode}: missing successful FreeANE execution")
    if mode == "dl" and "loaded FreeANE backend" not in report:
        raise RuntimeError("FreeANE plugin did not load")
    print(f"{mode}: {len(cases)} MUL_MAT cases passed", flush=True)
    return len(cases)


def smollm():
    model = Path.home() / ".cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf"
    if not model.exists():
        hub = Path(os.getenv("HF_HUB_CACHE", Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
        repo = "unsloth/SmolLM2-135M-Instruct-GGUF"
        revision = "9e6855bc4be717fca1ef21360a1db4b29d5c559a"
        model = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / model.name
        if not model.exists():
            parent = next(p for p in model.parents if p.exists())
            if shutil.disk_usage(parent).free < 512 * 1024**2:
                raise RuntimeError("Insufficient space for SmolLM2")
            subprocess.run(["hf", "download", repo, model.name, "--revision", revision], check=True)
    digest = hashlib.sha256()
    with model.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != "5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30":
        raise RuntimeError(f"Unexpected SmolLM2 checksum: {model}")
    return model


def wikitext():
    corpus = results.parent / "wiki.test.raw"
    if not corpus.exists():
        archive = results.parent / "wikitext-2-raw-v1.zip"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", archive,
                        "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"], check=True)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11":
            raise RuntimeError("Unexpected WikiText archive")
        with zipfile.ZipFile(archive) as z:
            corpus.write_bytes(z.read("wikitext-2-raw/wiki.test.raw"))
    if hashlib.sha256(corpus.read_bytes()).hexdigest() != "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08":
        raise RuntimeError("Unexpected WikiText corpus")
    return corpus


def estimate(report, device):
    lines = [line for line in report.splitlines() if "Final estimate:" in line]
    match = re.search(r"Final estimate: PPL = (\d+(?:\.\d+)?) \+/- (\d+(?:\.\d+)?)\s*$", lines[0]) if len(lines) == 1 else None
    if not match or Decimal(match[1]) <= 0 or report.count("Final estimate:") != 1:
        raise RuntimeError(f"Expected one valid perplexity estimate: {device}")
    if not re.search(r"over 100 chunks, n_ctx=512, batch_size=512\b", report):
        raise RuntimeError(f"Incomplete WikiText-2 run: {device}")
    if device == "none" and "FreeANE" in report:
        raise RuntimeError("CPU perplexity loaded FreeANE")
    if device == "FreeANE" and ("using device FreeANE" not in report or
                                not re.search(r"FreeANE: [1-9]\d* device submissions", report)):
        raise RuntimeError("Missing ANE perplexity submissions")
    return Decimal(match[1]), Decimal(match[2])


def report_perplexity(cpu_result, ane_result):
    cpu, cpu_err = cpu_result
    ane, ane_err = ane_result
    delta = abs(ane - cpu)
    passed = delta * 100 <= cpu
    platform_name = "Asahi" if linux else "macOS"
    text = (
        f"### WikiText-2 perplexity · {platform_name} · 100 × 512 tokens\n\n"
        "| CPU-only PPL | FreeANE PPL | Absolute Δ | Difference vs CPU | Limit | Result |\n"
        "| ---: | ---: | ---: | ---: | ---: | :--- |\n"
        f"| {cpu} ± {cpu_err} | {ane} ± {ane_err} | {delta:.4f} | {delta * 100 / cpu:.4f}% "
        f"| 1% | **{'Pass' if passed else 'Fail'}** |\n\n"
    )
    print(text, flush=True)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text)
    if not passed:
        raise RuntimeError("WikiText-2 perplexity differs from CPU by more than 1%")


def perplexity(cpu, model):
    corpus = wikitext()
    values = []
    for directory, device, layers in ((cpu, "none", "0"), (plugins, "FreeANE", "99")):
        out, log = run(directory, "ppl-" + device, "llama-perplexity", "-v", "-m", model, "-f", corpus,
                       "-c", "512", "-b", "512", "--chunks", "100", "-t", "4", "-fa", "on",
                       "-dev", device, "-ngl", layers)
        values.append(estimate(out + "\n" + log, device))
    report_perplexity(*values)


def log_host(label):
    with (results / "host.log").open("a") as f:
        print(label, platform.platform(), "load", os.getloadavg(), file=f)
        for policy in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
            freq = policy / "scaling_cur_freq"
            gov = policy / "scaling_governor"
            if os.access(freq, os.R_OK) and os.access(gov, os.R_OK):
                print(policy.name, gov.read_text().strip(), freq.read_text().strip(), "kHz", file=f)
        for sensor in Path("/sys/class/hwmon").glob("hwmon*/temp*_label"):
            value = sensor.with_name(sensor.name.replace("label", "input"))
            if os.access(value, os.R_OK) and os.access(sensor, os.R_OK):
                print(sensor.read_text().strip(), value.read_text().strip(), "mC", file=f)


def submissions(log):
    # Multiple GGML contexts can report the same cumulative device counter.
    values = re.findall(r"FreeANE: (\d+) device submissions", log)
    if not values:
        raise RuntimeError("Missing FreeANE counters")
    return max(map(int, values))


def decode_comparison(cpu, model, rounds=3):
    modes = [("CPU", cpu, "0", 4, False)]
    if os.getenv("FREEANE_CI_POLICY") == "1":
        modes.append(("Automatic (CPU decode)", plugins, "0", 4, False))
    modes.append(("Forced ANE", plugins, "1", 4, False))
    if linux and os.getenv("FREEANE_CI_POLICY") == "1":
        modes += [("ANE QKV", plugins, "1", 4, True), ("ANE QKV 1T", plugins, "1", 1, True)]
    samples = {label: [] for label, *_ in modes}
    affinity = ("-C", "f0", "--cpu-strict", "1") if linux else ()
    for i in range(rounds):
        for label, directory, force, threads, qkv in modes[::1 if i % 2 == 0 else -1]:
            host = directory == cpu
            name = f"decode-{label.split()[0]}-{threads}-{int(qkv)}-{i}"
            log_host(name)
            out, log = run(directory, name, "llama-bench", "-m", model, "-dev", "none" if host else "FreeANE",
                           "-ngl", "0" if host else "99", "-fa", "1", "-p", "0", "-n", "128",
                           "-t", str(threads), *affinity, "-r", "1", "-v", "-o", "json", policy=force, qkv=qkv)
            row, = json.loads(out)
            rate, = row["samples_ts"]
            if (row["backends"] != ("CPU" if host else "FreeANE") or row["n_gen"] != 128
                    or row["n_prompt"] or not 0 < rate < math.inf):
                raise RuntimeError(f"Invalid decode sample: {name}")
            count = 0 if host else submissions(log)
            if (count > 0) != (force == "1") or (host and "FreeANE:" in log) or "split projections" in log:
                raise RuntimeError(f"Unexpected device activity: {name}: {count}")
            samples[label].append((rate, count))
    (results / "decode.json").write_text(json.dumps(samples, indent=2) + "\n")
    for label, _, _, _, qkv in modes:
        if qkv and any(n >= base for (_, n), (_, base) in zip(samples[label], samples["Forced ANE"])):
            raise RuntimeError(f"QKV failed to reduce submissions: {label}")
    lines = ["### Isolated tg128", "", "| Mode | Median tok/s | Submissions including warmup |",
             "|---|---:|---:|"]
    for label, values in samples.items():
        rates, counts = zip(*values)
        lines.append(f"| {label} | {statistics.median(rates):.2f} | {min(counts)}–{max(counts)} |")
    return lines


def perplexity(cpu, model):
    chunks = int(os.getenv("FREEANE_PPL_CHUNKS", "4"))
    if chunks not in (4, 100):
        raise ValueError("FREEANE_PPL_CHUNKS must be 4 or 100")
    archive = results.parent / "wikitext-2-raw-v1.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", part,
                        "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"], check=True)
        part.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11":
        raise RuntimeError("WikiText-2 archive checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        text = z.read("wikitext-2-raw/wiki.test.raw")
    if hashlib.sha256(text).hexdigest() != "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08":
        raise RuntimeError("WikiText-2 corpus checksum mismatch")
    corpus = results.parent / "wiki.test.raw"
    corpus.write_bytes(text)
    values = []
    for directory, device, layers in ((cpu, "none", "0"), (plugins, "FreeANE", "99")):
        out, log = run(directory, f"ppl-{device}", "llama-perplexity", "-v", "-m", model, "-f", corpus,
                       "-c", "512", "-b", "512", "--chunks", str(chunks), "-t", "4", "-fa", "on",
                       "-dev", device, "-ngl", layers, policy="0")
        report = out + log
        match = re.search(r"Final estimate: PPL = ([\d.]+) ", report)
        if (not match or f"over {chunks} chunks" not in report or
                (directory == cpu and "FreeANE:" in log) or (directory == plugins and not submissions(log))):
            raise RuntimeError(f"Failed perplexity check: {device}")
        values.append(float(match[1]))
    if not all(0 < v < math.inf for v in values) or abs(values[1] / values[0] - 1) > .01:
        raise RuntimeError(f"WikiText-2 PPL differs by over 1%: {values}")
    return f"WikiText-2 ({chunks} × 512): CPU {values[0]}, FreeANE {values[1]}"


def write_summary(ops_summary, smollm_line, merged, host_loads, extra):
    lines = [
        "### FreeANE hardware results",
        "",
        f"- **Ops:** {ops_summary}",
        f"- **SmolLM2 greedy:** {smollm_line}",
    ]
    if host_loads:
        lines.append(f"- **1-min host load:** {min(host_loads):.2f}–{max(host_loads):.2f}")
        if max(host_loads) >= 3.0:
            print(f"::warning::High host load ({max(host_loads):.2f}) during benchmark; TPS may be noisy.", flush=True)
    lines += [
        "",
        "| Test | Configuration | Tokens/s | vs. CPU-only |",
        "| --- | --- | ---: | ---: |",
    ]
    for wl, prompt_tokens in (("pp512", 512), ("tg128", 0)):
        labels = {"CPU": "CPU-only (baseline)", gpu: f"{gpu} (GPU)",
                  "FreeANE": "FreeANE (NPU)" if prompt_tokens else "FreeANE (CPU)",
                  "FreeANE-forced": "FreeANE (NPU)"}
        rates = {}
        for name, rows in merged.items():
            for row in rows:
                if row["n_prompt"] == prompt_tokens:
                    rates[name] = statistics.median(row["samples_ts"])
        for i, (name, rate) in enumerate(sorted(rates.items(), key=lambda item: item[1], reverse=True)):
            test = f"`{wl}`" if i == 0 else ""
            lines.append(f"| {test} | {labels[name]} | {rate:,.2f} | {rate / rates['CPU']:.2f}× |")
    lines += ["", "Median of three runs. FreeANE defaults to CPU decode; the NPU decode row forces offload.",
              "", f"GPU reference: {gpu}, 31/31 layers offloaded, Flash Attention enabled.", ""]
    text = "\n".join(lines) + "\n"
    print("\n" + text, end="", flush=True)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a") as f:
            f.write(text)


def benchmark_alternated(cpu_dir, ane_dir, gpu_dir, model, rounds=3):
    devices, _ = run(gpu_dir, "gpu-devices", "llama-bench", "--list-devices")
    match = re.search(r"^\s*((?:Vulkan|MTL)\d+): .*Apple M1\b", devices, re.MULTILINE)
    if not match:
        raise RuntimeError(f"Apple M1 GPU unavailable: {devices}")
    targets = [
        ("CPU", cpu_dir, "none", "0"),
        ("FreeANE", ane_dir, "FreeANE", "99"),
        ("FreeANE-forced", ane_dir, "FreeANE", "99"),
        (gpu, gpu_dir, match[1], "99"),
    ]
    merged = {name: None for name, *_ in targets}
    host_loads = []
    for r in range(rounds):
        for backend, directory, device, layers in targets:
            forced = backend == "FreeANE-forced"
            host_loads.append(os.getloadavg()[0])
            log_host(f"{backend} round {r + 1}")
            out, log = run(directory, f"{backend}-{r + 1}", "llama-bench", "-m", model,
                         "-dev", device, "-ngl", layers, "-fa", "1", "-p", "0" if forced else "512",
                         "-n", "128", "-t", "4", "-r", "1", "-o", "json", "-v", force=forced)
            rows = json.loads(out)
            shapes = [(0, 128)] if forced else [(512, 0), (0, 128)]
            if [(row["n_prompt"], row["n_gen"]) for row in rows] != shapes:
                raise RuntimeError("Unexpected benchmark rows")
            if device == "FreeANE" and not re.search(r"FreeANE: [1-9]\d* device submissions", log):
                raise RuntimeError(f"Missing {backend} device submissions")
            expected = {"Metal": "MTL", "FreeANE-forced": "FreeANE"}.get(backend, backend)
            for row in rows:
                if (row["backends"] != expected or row["devices"] != device or
                        row["n_gpu_layers"] != int(layers) or row["n_threads"] != 4 or not row["flash_attn"]):
                    raise RuntimeError(f"Unexpected {backend} placement: {row}")
            if backend == gpu and not (
                    "offloaded 31/31 layers to GPU" in log and
                    re.search(rf"\b{device}(?:_Mapped)? model buffer size", log) and
                    re.search(r"flash_attn\s+= enabled", log)):
                raise RuntimeError(f"Missing full {gpu} offload or Flash Attention")
            if merged[backend] is None:
                merged[backend] = rows
            else:
                for dst, src in zip(merged[backend], rows):
                    dst["samples_ns"].extend(src["samples_ns"])
                    dst["samples_ts"].extend(src["samples_ts"])
    for backend, rows in merged.items():
        for row in rows:
            samples = row["samples_ts"]
            if len(samples) != rounds or not all(math.isfinite(t) and t > 0 for t in samples):
                raise RuntimeError(f"Invalid {backend} benchmark: {row}")
            row["avg_ts"] = statistics.mean(samples)
            row["stddev_ts"] = statistics.stdev(samples) if len(samples) > 1 else 0.0
            med = statistics.median(samples)
            cv = 100.0 * row["stddev_ts"] / row["avg_ts"]
            print(f'{backend} pp{row["n_prompt"]} tg{row["n_gen"]}: {samples}, median {med:.2f} tok/s (CV {cv:.1f}%)', flush=True)
        (results / (backend + ".out")).write_text(json.dumps(rows, indent=2) + "\n")
    return merged, host_loads


def main():
    if sys.argv[1:] not in ([], ["--ppl"], ["--bench"]):
        raise SystemExit("usage: ci_hardware.py [--ppl|--bench]")
    model = smollm()
    # GGML searches both the executable directory and cwd for plugins.
    with tempfile.TemporaryDirectory(dir=results.parent) as tmp:
        cpu = Path(tmp) / "cpu"
        cpu.mkdir()
        for file in plugins.iterdir():
            if file.is_file() and "freeane" not in file.name and (file.name.startswith("lib") or file.name in ("llama-bench", "llama-simple", "llama-perplexity")):
                shutil.copy2(file, cpu)
        if "--bench" not in sys.argv:
            perplexity(cpu, model)
        if "--ppl" in sys.argv:
            return
        linked = check_ops("linked")
        dl = check_ops("dl")
        args = ("llama-simple", "-m", model, "-n", "8", prompt)
        ref, cpu_log = run(cpu, "smollm-cpu", *args)
        actual, log = run(plugins, "smollm-ane", *args)
        submitted = re.search(r"FreeANE: ([1-9]\d*) device submissions", log)
        if "FreeANE" in cpu_log or not submitted or not all("decoded 8 tokens" in s for s in (cpu_log, log)):
            raise RuntimeError("SmolLM2 device isolation or decode failed")
        if not ref.startswith(prompt) or not ref[len(prompt):].strip() or ref != actual:
            raise RuntimeError("SmolLM2 greedy text mismatch")
        if os.getenv("FREEANE_CI_POLICY") == "1":
            for policy, qkv in (("0", False), ("1", True)):
                text, trace = run(plugins, f"greedy-{policy}", *args, policy=policy, qkv=qkv)
                if text != ref or not submissions(trace) or "decoded 8 tokens" not in trace:
                    raise RuntimeError(f"Greedy parity failure: {policy}")
        smollm_line = f"matched 8-token completion, {submitted[1]} device submissions"
        print(f"SmolLM2: {smollm_line}", flush=True)
        (results / "host.log").write_text("")
        gpu_dir = shutil.copytree(cpu, Path(tmp) / "gpu")
        shutil.copy2(Path(".ci/gpu/bin") / f"libggml-{gpu.lower()}.so", gpu_dir)
        merged, host_loads = benchmark_alternated(cpu, plugins, gpu_dir, model)
        write_summary(f"linked {linked}, dl {dl} MUL_MAT cases passed", smollm_line, merged, host_loads)


if __name__ == "__main__":
    main()
