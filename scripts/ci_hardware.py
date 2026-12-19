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
    # The 8192-wide cases exceed the macOS compiler's 4096-wide limit.
    if len(cases) < (16 if linux else 2) or (linux and not {"q8_0", "f16"}.issubset(cases)):
        raise RuntimeError(f"{mode}: unexpected MUL_MAT coverage: {cases}")
    if not re.search(r"Backend FreeANE:.*OK", report) or not re.search(r"FreeANE: [1-9]\d* device submissions", report):
        raise RuntimeError(f"{mode}: missing successful FreeANE execution")
    if mode == "dl" and "loaded FreeANE backend" not in report:
        raise RuntimeError("FreeANE plugin did not load")
    print(f"{mode}: {len(cases)} MUL_MAT cases passed")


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


def benchmark(directory, model, backend):
    with (results / "host.log").open("a") as f:
        print(backend, platform.platform(), "load", os.getloadavg(), file=f)
        for sensor in Path("/sys/class/hwmon").glob("hwmon*/temp*_label"):
            value = sensor.with_name(sensor.name.replace("label", "input"))
            if os.access(value, os.R_OK) and os.access(sensor, os.R_OK):
                print(sensor.read_text().strip(), value.read_text().strip(), "mC", file=f)
    device, layers = ("none", "0") if backend == "CPU" else ("FreeANE", "99")
    out, _ = run(directory, backend, "llama-bench", "-m", model, "-dev", device, "-ngl", layers,
                 "-fa", "1", "-p", "512", "-n", "128", "-t", "4", "-r", "3", "-o", "json")
    rows = json.loads(out)
    if [(r["n_prompt"], r["n_gen"]) for r in rows] != [(512, 0), (0, 128)]:
        raise RuntimeError("Unexpected benchmark rows")
    for row in rows:
        samples = row["samples_ts"]
        if row["backends"] != backend or len(samples) != 3 or not all(math.isfinite(t) and t > 0 for t in samples):
            raise RuntimeError(f"Invalid {backend} benchmark: {row}")
        print(f'{backend} pp{row["n_prompt"]} tg{row["n_gen"]}: {samples}, median {statistics.median(samples):.2f} tok/s')


def main():
    check_ops("linked")
    check_ops("dl")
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
        print(f"SmolLM2: matched 8-token completion, {submitted[1]} device submissions")
        (results / "host.log").write_text("")
        benchmark(cpu, model, "CPU")
        benchmark(plugins, model, "FreeANE")


if __name__ == "__main__":
    main()
