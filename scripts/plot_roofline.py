"""Render the measured GGML shape sweep. Requires matplotlib."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

shapes = {(576, 576): ("o", "Q / O"), (192, 576): ("s", "K / V"),
          (1536, 576): ("^", "FFN up / gate"), (576, 1536): ("D", "FFN down"),
          (49152, 576): ("P", "Vocabulary")}
rows = (1, 2, 4, 8, 16, 32, 33, 64, 128, 256, 512)
groups = defaultdict(list)
with Path(sys.argv[1]).open() as f:
    for sample in csv.DictReader(f):
        groups[tuple(int(sample[k]) for k in ("m", "n", "k"))].append(sample)
if set(groups) != {(m, n, k) for m in rows for n, k in shapes}:
    raise ValueError("Incomplete shape sweep")
for group in groups.values():
    if sorted(int(s["trial"]) for s in group) != [1, 2, 3] or not all(float(s["relative_l2"]) < 0.01 for s in group):
        raise ValueError("Missing trial or failed accuracy check")

ink = "#142d42"
fig, ax = plt.subplots(figsize=(11, 6.5))
fig.subplots_adjust(left=0.09, right=0.94, top=0.79, bottom=0.20)
fig.text(.09, .92, "Apple M1   /   SmolLM2 projection roofline", fontsize=20, weight="bold", color=ink)
fig.text(.09, .865, "Prepared GGML matmul  ·  FP16 weights  ·  FP32 inputs and outputs  ·  1 to 512 rows",
         fontsize=11, color="#506577")
ax.set(xscale="log", yscale="log", xlim=(.78, 460), xlabel="Arithmetic intensity (useful FLOP / logical byte)",
       ylabel="Throughput (GFLOP/s)")
ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.grid(which="major", color="#dfe6ec", lw=.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
for axis in ("left", "bottom"):
    ax.spines[axis].set_color("#b7c6cf")
ax.tick_params(which="both", colors=ink, length=0, pad=6)
ax.minorticks_off()
heights = []
for device, label, color in [("cpu", "CPU", "#2865c5"), ("ane", "FreeANE", "#00865f")]:
    points = []
    for (m, n, k), group in groups.items():
        us = [float(s[device + "_us"]) for s in group]
        if not all(math.isfinite(t) and t > 0 for t in us):
            raise ValueError("Invalid latency")
        flop = 2*m*n*k
        intensity = flop / (2*n*k + 4*m*(k+n))
        rate = flop / (1000*statistics.median(us))
        points.append((intensity, rate))
        heights.append(rate)
        ax.scatter(intensity, rate, color=color, marker=shapes[n, k][0], s=46, alpha=.78,
                   edgecolor="white", linewidth=.6, zorder=3)
    peak = max(y for x, y in points)
    slope = max(y/x for x, y in points)
    ax.plot([.85, peak/slope, 220], [.85*slope, peak, peak], color=color, lw=1.8, ls="--")
    ax.text(232, peak, f"{label}\n{peak:.1f}", va="center", weight="bold", color=color, fontsize=10)
    print(f"{label}: max {peak:.2f} GFLOP/s, max logical {slope:.2f} GB/s")
ax.set_ylim(min(heights)*.72, max(heights)*1.35)
ax.set_yticks([2**i for i in range(-6, 14) if ax.get_ylim()[0] <= 2**i <= ax.get_ylim()[1]])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.legend(handles=[Line2D([], [], ls="", marker=marker, color=ink, label=name) for marker, name in shapes.values()],
          ncol=5, loc="lower left", bbox_to_anchor=(0, 1), frameon=False,
          columnspacing=1.2, handletextpad=.3, fontsize=9)
fig.text(.09, .054, "Points: medians of three trials per shape. Dashed lines: empirical bounds for this sweep only.",
         color=ink, fontsize=10)
fig.text(.09, .022, "Asahi Linux  ·  CPUs 4–7  ·  shared host  ·  clocks unpinned  ·  logical bytes exclude padding and repeated transfers",
         color="#506577", fontsize=9)
fig.savefig(sys.argv[2], dpi=160)
