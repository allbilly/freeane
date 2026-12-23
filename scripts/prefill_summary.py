"""Summarize SmolLM2 pp512 traces, keeping the initial warm-up separate."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def passes(path):
    result, group = [], []
    with path.open() as f:
        for row in csv.DictReader(f):
            shape = tuple(int(row[k]) for k in ("m", "n", "k"))
            group.append((shape, int(row["submissions"]), float(row["us"])))
            if shape == (1, 49152, 576):
                result.append(group)
                group = []
    if group or not result or any([r[0] for r in g] != [r[0] for r in result[0]] for g in result):
        raise ValueError(f"{path}: incomplete or inconsistent prompt traces")
    return result


def main(root):
    reference = None
    with (root / "trials.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["mode", "trial", "wall_ms", "tok_s", "calls", "submissions", "run_ms", "other_ms"])
        for name in ("cpu", "native", "split32"):
            raw, saved = root / f"{name}.json", root / f"{name}-bench.json"
            if raw.exists():
                bench, = json.loads(raw.read_text())
                bench["model_filename"] = Path(bench["model_filename"]).name
                saved.write_text(json.dumps(bench, indent=2) + "\n")
            else:
                bench = json.loads(saved.read_text())
            samples = bench["samples_ns"]
            if bench["n_prompt"] != 512 or bench["n_gen"] or len(samples) != 5:
                raise ValueError("expected five pp512 samples")
            print(name, "median tok/s", round(512e9/median(samples), 2))
            if name == "cpu":
                if "FreeANE" in bench["backends"]:
                    raise ValueError("CPU run loaded FreeANE")
                for i, ns in enumerate(samples, 1):
                    out.writerow([name, i, ns/1e6, round(512e9/ns, 3), "", "", "", ""])
                continue
            warm, *groups = passes(root / f"{name}.csv")
            shapes = [r[0] for r in warm]
            if len(groups) != len(samples) or (reference and shapes != reference):
                raise ValueError("warm-up or shape sequence mismatch")
            reference = shapes
            for i, (ns, g) in enumerate(zip(samples, groups), 1):
                run = sum(r[2] for r in g)/1000
                if run > ns/1e6:
                    raise ValueError("call time exceeds wall time")
                out.writerow([name, i, ns/1e6, round(512e9/ns, 3), len(g), sum(r[1] for r in g),
                              round(run, 6), round(ns/1e6-run, 6)])
            for shape in dict.fromkeys(shapes):
                totals = [sum(r[2] for r in g if r[0] == shape)/1000 for g in groups]
                print(shape, shapes.count(shape), "calls, median total ms", round(median(totals), 3))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
