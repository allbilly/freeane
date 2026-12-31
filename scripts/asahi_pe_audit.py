"""Offline preflight for candidate two-source PE tasks; never submits."""
import argparse
import hashlib
import re
import struct
import zlib
from pathlib import Path

from h13_common_decode import hwx_text, task_values, u32


def programs(path):
    if path.suffix == ".inc":
        arrays = re.findall(r"char ((?:qkv|ffn)\d+)\[\] = \{([^}]+)", path.read_text())
        if not arrays:
            raise ValueError(f"{path}: missing QKV/FFN command arrays")
        for name, data in arrays:
            yield name, bytes(map(int, re.findall(r"\d+", data)))
    elif path.suffix == ".zlib":
        data = zlib.decompress(path.read_bytes())
        yield path.parent.name, hwx_text(data) if data.startswith(b"\xce\xfa\xef\xbe") else data
    else:
        data = path.read_bytes()
        yield path.name, hwx_text(data) if path.suffix == ".hwx" else data


def cross_swap(a, b):
    """Check a pair of isolated compiler tasks without changing DMA geometry."""
    cases = []
    for height, data in ((2, a), (4, b)):
        regs, offsets = task_values(data, 0)
        if (u32(data, 28) or regs.get(0x480c) != 288 or
                (regs[0] >> 16) & 0x7fff != height or
                regs.get(0x34, 0) & 0x30 != 0x30):
            raise ValueError(f"expected isolated stride-288 two-source H={height} task")
        cases.append((data, regs, offsets))
    if (cases[0][1][0] & 0x7fff) != (cases[1][1][0] & 0x7fff):
        raise ValueError("mismatched widths")
    forced = []
    for i, (data, regs, offsets) in enumerate(cases):
        other = cases[1-i][1]
        if regs[0x4824] == other[0x4824]:
            raise ValueError("identical second-source row strides")
        changed = bytearray(data)
        struct.pack_into("<I", changed, offsets[0x4824], other[0x4824])
        decoded, locations = task_values(changed, 0)
        if locations != offsets or decoded != {**regs, 0x4824: other[0x4824]}:
            raise ValueError("unexpected cross-swap changes")
        forced.append(bytes(changed))
    return forced


def audit(name, data):
    pos = count = candidates = 0
    while True:
        end = u32(data, pos + 28)
        if end and not pos + 40 <= end <= len(data):
            raise ValueError("invalid task link")
        task = bytearray(data[pos:end or len(data)])
        struct.pack_into("<I", task, 28, 0)
        regs, offsets = task_values(task, 0)
        count += 1
        if regs.get(0x34, 0) & 0x30 == 0x30 and 0x30 in regs:
            candidates += 1
            for bit in range(11):
                changed = task.copy()
                value = regs[0x30] ^ (1 << bit)
                struct.pack_into("<I", changed, offsets[0x30], value)
                decoded, locations = task_values(changed, 0)
                if locations != offsets or decoded != {**regs, 0x30: value}:
                    raise ValueError(f"{name}: failed bit {bit} round trip")
            print(f"{name} task={pos:#x} flags={regs[0x30]:#x} "
                  f"height={(regs[0] >> 16) & 0x7fff} stride={regs[0x480c]} "
                  f"patch={regs[0x2c]:#x} L2={regs[0x4824]:#x} decoded=11/11")
        pos = u32(data, pos + 28)
        if not pos:
            break
    print(f"{name} tasks={count} candidates={candidates} sha256={hashlib.sha256(data).hexdigest()}")
    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-swap", action="store_true",
                        help="verify two isolated H=2/H=4 compiler tasks offline")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if args.cross_swap:
        pair = [data for path in args.files for _, data in programs(path)]
        if len(pair) != 2:
            parser.error("expected exactly two command streams")
        for case, data in zip("ABCD", pair + cross_swap(*pair)):
            regs, _ = task_values(data, 0)
            print(f"{case} patch={regs[0x2c]:#x} L2={regs[0x4824]:#x} "
                  f"sha256={hashlib.sha256(data).hexdigest()}")
        parser.exit()
    if not sum(audit(name, data) for path in args.files for name, data in programs(path)):
        parser.exit(1, "No candidate two-source tasks; hardware proof unavailable.\n")
