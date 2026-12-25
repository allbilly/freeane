"""Summarize the SmolLM2 projection replay, excluding the large control."""
import csv
import statistics
import sys
from collections import defaultdict


def summarize(path):
    shapes = {(960, 576): 30, (576, 576): 30, (3072, 576): 30,
              (576, 1536): 30, (49152, 576): 1}
    trials = defaultdict(dict)
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["n"]), int(row["k"])
            if key not in shapes:
                continue
            trial = int(row["trial"])
            total, submit = float(row["total_us"]), float(row["ioctl_us"])
            if (trial in trials[key] or int(row["layers"]) != shapes[key]
                    or not 0 < submit <= total < float("inf") or float(row["submissions"]) <= 0):
                raise ValueError(f"Invalid trial in {path}: {row}")
            trials[key][trial] = total, submit
    if any(set(trials[key]) != set(range(1, 8)) for key in shapes):
        raise ValueError(f"Incomplete replay: {path}")
    total, submit = (sum(layers * statistics.median(t[i] for t in trials[key].values())
                         for key, layers in shapes.items()) for i in range(2))
    size = sum(2 * n * k * layers for (n, k), layers in shapes.items())
    return total / 1000, submit / 1000, size / total / 1000


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 scripts/decode_summary.py PROFILE.csv ...")
    for path in sys.argv[1:]:
        ms, ioctl, rate = summarize(path)
        print(f"{path}: QKV grouped {ms:.3f} ms, ioctl {ioctl:.3f} ms, {rate:.2f} logical GB/s")
