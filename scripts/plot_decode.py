"""plot_decode.py BEFORE.csv AFTER.csv OUT.png"""
import csv
import math
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = (1, 2, 4, 8, 9, 16, 32)
shapes = {"QKV": (960, 576), "KV": (384, 576), "Q / O": (576, 576),
          "Gate + up": (3072, 576), "Down": (576, 1536), "Vocab": (49152, 576)}


def load(path):
    groups = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            m, n, k, layers = (int(r[d]) for d in ("m", "n", "k", "layers"))
            if (layers != (1 if n == 49152 else 30) or not 0 <= float(r["relative_l2"]) < .01
                    or not float(r["submissions"]) >= 1):
                raise ValueError(r)
            groups[m, n, k].append(r)
    if set(groups) != {(m, n, k) for m in rows for n, k in shapes.values()}:
        raise ValueError("Incomplete replay")
    for samples in groups.values():
        if sorted(int(r["trial"]) for r in samples) != list(range(1, 7)):
            raise ValueError("Expected six trials")
        for r in samples:
            for key in ("cpu_us", "ane_us"):
                if not 0 < float(r[key]) < math.inf:
                    raise ValueError("Invalid latency")
    return groups


def median(data, key, m, name):
    return statistics.median(float(r[key]) for r in data[(m, *shapes[name])])


def project(data, key, m, fused):
    names = (["QKV"] if fused else ["Q / O", "KV"]) + ["Q / O", "Gate + up", "Down", "Vocab"]
    return sum(median(data, key, m, name) * (1 if name == "Vocab" else 30) for name in names)


if len(sys.argv) != 4:
    raise SystemExit(__doc__)
before, after = map(load, sys.argv[1:3])
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.8))
fig.subplots_adjust(left=.08, right=.975, bottom=.21, top=.75, wspace=.23)
fig.text(.08, .905, "Apple M1   /   SmolLM2 decode projections", fontsize=20, weight="bold", color="#142d42")
fig.text(.08, .845, "Asahi Linux   ·   FP16 weights   ·   30 distinct layer matrices per shape   ·   six alternating trials",
         fontsize=11, color="#506577")
for ax in (left, right):
    ax.grid(axis="y", color="#dfe6ec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=6)
for label, data, key, color in (("CPU (4 threads)", after, "cpu_us", "#2865c5"),
                                ("ANE before", before, "ane_us", "#cb7027"),
                                ("ANE after", after, "ane_us", "#00865f")):
    # Same QKV grouping for all curves isolates the runtime schedule change.
    flops = 2 * (30 * (960*576 + 576*576 + 3072*576 + 576*1536) + 49152*576)
    activation_bytes = 4 * (30 * (960+576 + 576+576 + 3072+576 + 576+1536) + 49152+576)
    intensity = [m*flops/(flops+m*activation_bytes) for m in rows]
    times = [project(data, key, m, True) for m in rows]
    rates = [m*flops/(us*1000) for m, us in zip(rows, times)]
    left.plot(intensity, rates, "o-", color=color, label=label, linewidth=2, markersize=5)
    print(label, "projection ms", [round(us/1000, 2) for us in times])
left.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (useful FLOP / logical byte)",
         ylabel="Projection throughput (GFLOP/s)", title="Fused QKV  ·  1 to 32 rows")
left.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
left.set_yticks([16, 32, 64, 128, 256, 512], ["16", "32", "64", "128", "256", "512"])
left.minorticks_off()
left.legend(frameon=False)
names = ["Q / O", "KV", "QKV", "Gate + up", "Down", "Vocab"]
for i, (label, key, color) in enumerate([("CPU", "cpu_us", "#2865c5"), ("ANE", "ane_us", "#00865f")]):
    values = [median(after, key, 1, name) * (1 if name == "Vocab" else 30) / 1000 for name in names]
    bars = right.bar([j + (i-.5)*.38 for j in range(len(names))], values, .37, color=color, label=label)
    right.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
right.set_xticks(range(len(names)), names, fontsize=9)
right.set(ylabel="Time across model (ms)", title="Single row  ·  cost by projection")
right.set_ylim(0, right.get_ylim()[1]*1.18)
right.legend(frameon=False, loc="upper left")
fig.text(.08, .065, "QKV replaces Q + KV; O remains. Each bar counts one projection per layer or one vocabulary head.",
         fontsize=10, color="#506577")
fig.text(.08, .025, "Sum of median kernel times. Excludes attention, sampling, scheduling and weight preparation.",
         fontsize=10, color="#506577")
fig.savefig(sys.argv[3], dpi=160)
