"""Compare CPU, forced ANE and concurrent split decode on the same M1 cores."""
import json
import os
import re
import statistics
import sys
import tempfile
import shutil
from pathlib import Path

from ci_hardware import plugins, results, run, smollm, submissions, prompt


def compare(cpu, modes, rounds):
    model = smollm()
    samples = {mode: [] for mode in modes}
    if rounds < 1 or any(m not in ("cpu", "ane", "auto") for m in modes):
        raise ValueError("expected positive round count and modes cpu, ane, auto")
    os.environ.pop("LLAMA_FREEANE_SPLIT", None)
    ref, log = run(cpu, "split-ref", "llama-simple", "-m", model, "-n", "8", prompt)
    if "FreeANE" in log or "decoded 8 tokens" not in log:
        raise RuntimeError("CPU isolation failure")
    for i in range(rounds):
        for mode in modes[::1 if i % 2 == 0 else -1]:
            host = mode == "cpu"
            os.environ.pop("LLAMA_FREEANE_SPLIT", None)
            if mode not in ("cpu", "ane"):
                os.environ["LLAMA_FREEANE_SPLIT"] = mode
            if not i and not host:
                text, log = run(plugins, f"split-check-{mode}", "llama-simple", "-m", model,
                                "-n", "8", prompt, qkv=True)
                if text != ref or not submissions(log):
                    raise RuntimeError(f"greedy mismatch: {mode}")
            out, log = run(cpu if host else plugins, f"split-{mode}-{i}", "llama-bench",
                           "-m", model, "-dev", "none" if host else "FreeANE", "-ngl", "0" if host else "99",
                           "-fa", "1", "-p", "0", "-n", "128", "-t", "4" if host else "1",
                           "-C", "f0", "--cpu-strict", "1", "-r", "1", "-v", "-o", "json", qkv=not host)
            row, = json.loads(out)
            rate, = row["samples_ts"]
            count = 0 if host else submissions(log)
            if (host and "FreeANE" in log) or (not host and not count) or row["n_gen"] != 128:
                raise RuntimeError(f"invalid placement: {mode}")
            split = sum(map(int, re.findall(r"FreeANE: (\d+) split projections", log)))
            if (mode == "auto") != (split > 0) or split > count:
                raise RuntimeError(f"unexpected split count: {mode}: {split}")
            samples[mode].append([rate, count, split])
            print(i, mode, rate, count, split, flush=True)
    for mode, values in samples.items():
        print(mode, "median", statistics.median(x[0] for x in values))
    (results / "split.json").write_text(json.dumps(samples, indent=2) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=results.parent) as tmp:
        for file in plugins.iterdir():
            if file.is_file() and "freeane" not in file.name and (
                    file.name.startswith("lib") or file.name in ("llama-bench", "llama-simple")):
                shutil.copy2(file, tmp)
        compare(Path(tmp), sys.argv[2:] or ["cpu", "ane", "auto"], int(sys.argv[1]) if len(sys.argv) > 1 else 4)
