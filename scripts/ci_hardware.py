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
import tempfile
from pathlib import Path

results = Path(".ci/results").resolve()
plugins = Path(".ci/dl/bin").resolve()
linux = platform.system() == "Linux"
pin = ["taskset", "-c", "4-7"] if linux else []
prompt = ("The history of the printing press begins with movable type in East Asia. "
          "By the fifteenth century, metal type and oil-based ink made books cheap enough for ordinary")


def run(directory, name, *args):
    log = results / (name + ".log")
    with log.open("w") as stderr:
        proc = subprocess.run([*pin, directory / args[0], *args[1:]], cwd=directory,
                              stdout=subprocess.PIPE, stderr=stderr, text=True, check=False)
    (results / (name + ".out")).write_text(proc.stdout)
    messages = log.read_text()
    if proc.returncode:
        raise RuntimeError(f"{name} exited {proc.returncode}: {messages[-1500:]}")
    return proc.stdout, messages


def check_ops(mode):
    out, log = run(Path(f".ci/{mode}/bin").resolve(), mode, "test-backend-ops", "test", "-b", "FreeANE", "-o", "MUL_MAT")
    report = out + log
    cases = re.findall(r"MUL_MAT\(type_a=(\w+),.*OK", report)
    # All 161 M >= 1 MUL_MAT cases on Linux; macOS shape limits leave 2 supported cases.
    if len(cases) < (161 if linux else 2) or (linux and not {"q8_0", "f16"}.issubset(cases)):
        raise RuntimeError(f"{mode}: unexpected MUL_MAT coverage: {cases}")
    if not re.search(r"Backend FreeANE:.*OK", report) or not re.search(r"FreeANE: [1-9]\d* device submissions", report):
        raise RuntimeError(f"{mode}: missing successful FreeANE execution")
    if mode == "dl" and "loaded FreeANE backend" not in report:
        raise RuntimeError("FreeANE plugin did not load")
    print(f"{mode}: {len(cases)} MUL_MAT cases passed", flush=True)
    return len(cases)


def smollm():
    model = Path.home() / ".cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf"
    model.parent.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/9e6855bc4be717fca1ef21360a1db4b29d5c559a/"
    source = model if model.exists() else model.with_suffix(".part")
    if source != model:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", source, url + model.name], check=True)
    digest = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != "5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30":
        raise RuntimeError(f"Unexpected SmolLM2 checksum: {source}")
    if source != model:
        source.replace(model)
    return model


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


def write_summary(ops_summary, smollm_line, merged, host_loads):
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
        "| Workload | Backend | Median tok/s | Range | CV | FreeANE / CPU |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for wl, np, ng in (("pp512", 512, 0), ("tg128", 0, 128)):
        cpu_row = next(r for r in merged["CPU"] if (r["n_prompt"], r["n_gen"]) == (np, ng))
        ane_row = next(r for r in merged["FreeANE"] if (r["n_prompt"], r["n_gen"]) == (np, ng))
        cpu_med = statistics.median(cpu_row["samples_ts"])
        for name, row in (("CPU", cpu_row), ("FreeANE", ane_row)):
            s = row["samples_ts"]
            med = statistics.median(s)
            cv = 100.0 * statistics.stdev(s) / statistics.mean(s) if len(s) > 1 else 0.0
            lines.append(
                f"| `{wl}` | {name} | {med:.3f} | {min(s):.3f}–{max(s):.3f} | {cv:.1f}% | **{med / cpu_med:.2f}×** |"
            )
    text = "\n".join(lines) + "\n"
    print("\n" + text, end="", flush=True)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a") as f:
            f.write(text)


def benchmark_alternated(cpu_dir, ane_dir, model, rounds=3):
    merged = {"CPU": None, "FreeANE": None}
    host_loads = []
    for r in range(rounds):
        for backend, directory, device, layers in (
            ("CPU", cpu_dir, "none", "0"),
            ("FreeANE", ane_dir, "FreeANE", "99"),
        ):
            host_loads.append(os.getloadavg()[0])
            log_host(f"{backend} round {r + 1}")
            out, _ = run(directory, f"{backend}-{r + 1}", "llama-bench", "-m", model,
                         "-dev", device, "-ngl", layers, "-fa", "1", "-p", "512",
                         "-n", "128", "-t", "4", "-r", "1", "-o", "json")
            rows = json.loads(out)
            if [(row["n_prompt"], row["n_gen"]) for row in rows] != [(512, 0), (0, 128)]:
                raise RuntimeError("Unexpected benchmark rows")
            if merged[backend] is None:
                merged[backend] = rows
            else:
                for dst, src in zip(merged[backend], rows):
                    dst["samples_ns"].extend(src["samples_ns"])
                    dst["samples_ts"].extend(src["samples_ts"])
    for backend, rows in merged.items():
        for row in rows:
            samples = row["samples_ts"]
            if row["backends"] != backend or len(samples) != rounds or not all(math.isfinite(t) and t > 0 for t in samples):
                raise RuntimeError(f"Invalid {backend} benchmark: {row}")
            row["avg_ts"] = statistics.mean(samples)
            row["stddev_ts"] = statistics.stdev(samples) if len(samples) > 1 else 0.0
            med = statistics.median(samples)
            cv = 100.0 * row["stddev_ts"] / row["avg_ts"]
            print(f'{backend} pp{row["n_prompt"]} tg{row["n_gen"]}: {samples}, median {med:.2f} tok/s (CV {cv:.1f}%)', flush=True)
        (results / (backend + ".out")).write_text(json.dumps(rows, indent=2) + "\n")
    return merged, host_loads


def main():
    linked = check_ops("linked")
    dl = check_ops("dl")
    model = smollm()
    # GGML searches both the executable directory and cwd for plugins.
    with tempfile.TemporaryDirectory(dir=results.parent) as tmp:
        cpu = Path(tmp)
        for file in plugins.iterdir():
            if file.is_file() and "freeane" not in file.name and (file.name.startswith("lib") or file.name in ("llama-bench", "llama-simple")):
                shutil.copy2(file, cpu)
        args = ("llama-simple", "-m", model, "-n", "8", prompt)
        ref, cpu_log = run(cpu, "smollm-cpu", *args)
        actual, log = run(plugins, "smollm-ane", *args)
        submitted = re.search(r"FreeANE: ([1-9]\d*) device submissions", log)
        if "FreeANE" in cpu_log or not submitted or not all("decoded 8 tokens" in s for s in (cpu_log, log)):
            raise RuntimeError("SmolLM2 device isolation or decode failed")
        if not ref.startswith(prompt) or not ref[len(prompt):].strip() or ref != actual:
            raise RuntimeError("SmolLM2 greedy text mismatch")
        smollm_line = f"matched 8-token completion, {submitted[1]} device submissions"
        print(f"SmolLM2: {smollm_line}", flush=True)
        (results / "host.log").write_text("")
        merged, host_loads = benchmark_alternated(cpu, plugins, model)
        write_summary(f"linked {linked}, dl {dl} MUL_MAT cases passed", smollm_line, merged, host_loads)


if __name__ == "__main__":
    main()
