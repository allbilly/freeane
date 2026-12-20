"""Render the measured GGML shape sweep. Requires matplotlib.

Usage: plot_roofline.py OUT.png LABEL=CSV [LABEL=CSV ...]
"""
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


def load(path):
    groups = defaultdict(list)
    with Path(path).open() as f:
        for sample in csv.DictReader(f):
            groups[tuple(int(sample[k]) for k in ("m", "n", "k"))].append(sample)
    if set(groups) != {(m, n, k) for m in rows for n, k in shapes}:
        raise ValueError(f"{path}: incomplete shape sweep")
    for group in groups.values():
        if sorted(int(s["trial"]) for s in group) != [1, 2, 3] or not all(float(s["relative_l2"]) < 0.01 for s in group):
            raise ValueError(f"{path}: missing trial or failed accuracy check")
    return groups


if len(sys.argv) < 3:
    raise SystemExit(__doc__)
hosts = []
for arg in sys.argv[2:]:
    label, sep, path = arg.partition("=")
    if not sep or not label or not path:
        raise SystemExit(__doc__)
    hosts.append((label, load(path)))

ink = "#142d42"
fig, grid = plt.subplots(1, len(hosts), figsize=(5.7*len(hosts)+0.8, 6.5), sharex=True, sharey=True, squeeze=False)
axes = grid[0]
fig.subplots_adjust(left=.075, right=.95, top=.78, bottom=.19, wspace=.08)
fig.text(.075, .92, "Apple M1   /   SmolLM2 projection roofline", fontsize=20, weight="bold", color=ink)
fig.text(.075, .868, "Prepared GGML matmul  ·  FP16 weights  ·  FP32 inputs and outputs  ·  1 to 512 rows  ·  one panel per host",
         fontsize=11, color="#506577")
heights = []
for ax, (label, groups) in zip(axes, hosts):
    ax.set(xscale="log", yscale="log", xlim=(.78, 460), xlabel="Arithmetic intensity (useful FLOP / logical byte)")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.grid(which="major", color="#dfe6ec", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for axis in ("left", "bottom"):
        ax.spines[axis].set_color("#b7c6cf")
    ax.tick_params(which="both", colors=ink, length=0, pad=6)
    ax.minorticks_off()
    ax.text(.02, .97, label, transform=ax.transAxes, va="top", color=ink, fontsize=13, weight="bold")
    for device, name, color in [("cpu", "CPU", "#2865c5"), ("ane", "FreeANE", "#00865f")]:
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
        ax.text(232, peak, f"{name}\n{peak:.1f}", va="center", weight="bold", color=color, fontsize=10)
        print(f"{label} {name}: max {peak:.2f} GFLOP/s, max logical {slope:.2f} GB/s")
axes[0].set_ylabel("Throughput (GFLOP/s)")
for ax in axes:
    ax.set_ylim(min(heights)*.72, max(heights)*1.35)
    ax.set_yticks([2**i for i in range(-6, 14) if ax.get_ylim()[0] <= 2**i <= ax.get_ylim()[1]])
    ax.yaxis.set_major_formatter(ScalarFormatter())
fig.legend(handles=[Line2D([], [], ls="", marker=marker, color=ink, label=name) for marker, name in shapes.values()],
           ncol=5, loc="upper left", bbox_to_anchor=(.068, .845), frameon=False,
           columnspacing=1.2, handletextpad=.3, fontsize=9)
fig.text(.075, .054, "Points: medians of three trials per shape. Dashed lines: empirical bounds for this sweep only.",
         color=ink, fontsize=10)
fig.text(.075, .022, "Shared hosts  ·  clocks unpinned  ·  logical bytes exclude padding and repeated transfers",
         color="#506577", fontsize=9)
fig.savefig(sys.argv[1], dpi=160)
