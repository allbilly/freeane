"""Summarize FREEANE_PHASE_PROBE lines for prepared 32x576x576.

Usage: python3 scripts/phase_probe_analyze.py PHASE.LOG PHASE.OUT
Requires exactly 3072 phase lines (1024 calls x 3 trials, as in
scripts/ci_matmul.cpp) and three trial medians in PHASE.OUT. Prints
median ns per phase and each phase's share of the median chunk total.
"""
import re
import statistics
import sys
from pathlib import Path

LINE = re.compile(r"^phase32x576x576 scale=(\d+) eval=(\d+) undo=(\d+) total=(\d+)$")


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    rows = []
    for line in Path(sys.argv[1]).read_text().splitlines():
        match = LINE.match(line)
        if match:
            rows.append(tuple(map(int, match.groups())))
    if len(rows) != 3072:
        print(f"Expected 3072 phase lines, found {len(rows)}", file=sys.stderr)
        return 1
    trials = [float(line.split()[1]) for line in Path(sys.argv[2]).read_text().splitlines()
              if line.startswith("prepared:32x576x576 ")]
    if len(trials) != 3:
        print(f"Expected 3 trial medians, found {len(trials)}", file=sys.stderr)
        return 1
    medians = [statistics.median(col) for col in zip(*rows)]
    print(f"prepared 32x576x576 trial medians (us/call): {trials}")
    for name, median in zip(("scale", "eval", "undo", "total"), medians):
        print(f"{name}: median {median / 1000:.2f} us ({100 * median / medians[-1]:.1f}% of chunk)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
