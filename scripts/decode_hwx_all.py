#!/usr/bin/env python3
"""Decode every task in an H13 HWX file with h13_common_decode.py.

Walks the +0x1c next-task chain and emits one JSON object per task
with the candidate-decoded Common 0x0028/0x002c/0x0030 and L2
0x4824 fields. Candidate decoding only; hardware semantics are
pending Asahi proof. Example:

  python3 scripts/decode_hwx_all.py .ci/all-mil-hwx/segment-3/model.hwx
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h13_common_decode import (
    COMMON_0028_ADDR, COMMON_002C_ADDR, COMMON_0030_ADDR, L2_4824_ADDR,
    decode_common_0028, decode_common_002c, decode_common_0030, decode_l2_4824,
    hwx_text, task_values, u32,
)

DECODERS = (
    (COMMON_0028_ADDR, decode_common_0028),
    (COMMON_002C_ADDR, decode_common_002c),
    (COMMON_0030_ADDR, decode_common_0030),
    (L2_4824_ADDR, decode_l2_4824),
)


def decode_all(path: Path) -> list[dict]:
    text = hwx_text(path.read_bytes())
    tasks, pos = [], 0
    while True:
        if pos + 40 > len(text):
            raise ValueError(f"{path}: truncated task at {pos}")
        values, offsets = task_values(text, pos)
        tasks.append({
            "task_byte_offset": pos,
            **{f"0x{addr:04x}": {
                "task_byte_offset": offsets[addr] - pos if addr in offsets else None,
                "fields": decode(values),
            } for addr, decode in DECODERS},
        })
        nxt = u32(text, pos + 28)
        if nxt == 0:
            return tasks
        if pos + 40 > nxt or nxt > len(text):
            raise ValueError(f"{path}: invalid task link {pos} -> {nxt}")
        pos = nxt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(json.dumps(decode_all(args.input), indent=2))


if __name__ == "__main__":
    main()
