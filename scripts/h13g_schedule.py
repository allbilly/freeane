"""Offline M1 DFlash schedule comparison. Run as python -m scripts.h13g_schedule CACHE."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from scripts.h13_common_decode import hwx_text, packet_values, u32
from scripts.h13g_segments import programs


def tasks(text):
    if len(text) < 40:
        raise ValueError("missing command data; rebuild test-h13g-linear or specify --linear")
    pos = 0
    state = {}
    while True:
        nxt = u32(text, pos + 28)
        start = pos + (44 if u32(text, pos + 24) & (1 << 24) else 40)
        if nxt and not start <= nxt < len(text):
            raise ValueError("bad descriptor link")
        writes, _ = packet_values(text, start, nxt or len(text))
        if not writes:
            raise ValueError("empty descriptor")
        state.update(writes)
        # Register snapshots alone cannot tell whether the current task
        # uses a bank. Read bindings from this descriptor's own header.
        yield state.copy(), u32(text, pos + 32), u32(text, pos + 36)
        if not nxt:
            break
        pos = nxt


def summarize(name, text, writer):
    rows = list(tasks(text))
    types = Counter()
    reads = writes = 0
    sequence = []
    for regs, ports, kernels in rows:
        reads += bool(ports & (32 | 32 << 6))
        writes += bool(ports & (32 << 12))
        kernel = regs.get(0xc800)
        shape = (regs[0] & 32767, regs[12] & 131071, regs[16] & 131071)
        kind = "-"
        if kernel == 0x66 and kernels & 32:
            kind = "L"
        if kernel == 0x10082 and kernels & 63 == 0x23:
            kind = {(264, 128, 8): "Q", (128, 264, 8): "V"}.get(shape, "D")
        types[kind] += 1
        sequence.append(kind)
    pattern = "Q"*16 + "-"*6 + "V"*16
    schedule = "".join(sequence)
    starts = [i for i in range(len(rows)) if schedule.startswith(pattern, i)]
    strides = Counter(b-a for a, b in zip(starts, starts[1:]))
    # Check the observed tiled SwiGLU candidate independently of task numbers.
    def ffn_op(row):
        r, ports, k = row
        if ports & (32 << 12) or r[16] != 256:
            return "-"
        if r[0xc800] == 0x66 and k & 32 and r[12] == 1024:
            return {0x101c00: "U", 0x121c00: "G"}.get(r[0xc804], "-")
        return "M" if r[0xc800] == 0x80 and r[0x8800] == 0x80004 else "-"

    ffn_groups = "".join(map(ffn_op, rows)).count("UGM" + "GUM"*11)
    writer.writerow([name, len(rows), reads, writes, types["L"], types["Q"], types["V"],
                     types["D"], ffn_groups, len(starts), starts[0] if starts else "",
                     ";".join(map(str, sorted(strides))), hashlib.sha256(text).hexdigest()])
    for i in starts:
        for offset, size in [(0, 0x100), (22, 0x240)]:
            group = rows[i+offset:i+offset+16]
            bases = [r[0][0x1f848] for r in group]
            if any(a-b != size for a, b in zip(bases, bases[1:])):
                raise ValueError(f"{name} task {i+offset}: unexpected lane 0 base stride")
            if any(r[0][0x1f888] != size for r in group):
                raise ValueError(f"{name} task {i+offset}: unexpected lane 0 size")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--linear", type=Path, default=Path(".ci/native-runtime/test-h13g-linear"))
    args = parser.parse_args()
    stack = json.loads((args.cache/"stack.json").read_text())
    if (stack["block"], stack["capacity"], stack["bits"]) != (8, 256, 6):
        raise ValueError("expected M1 B=8 K=256 LUT6 fixture")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["program", "tasks", "read_bound", "write_bound", "lut6", "qk_candidate",
                     "av_candidate", "other_dynamic", "ffn_groups", "attention_groups", "first_group",
                     "group_strides", "text_sha256"])
    for artifact in stack["artifacts"]:
        name = artifact["program"]
        data = (args.cache/"programs"/name/"hwx/model.hwx").read_bytes()
        if hashlib.sha256(data).hexdigest() != artifact["hwx_sha256"]:
            raise ValueError(f"{name}: HWX hash mismatch")
        summarize("apple_"+name, hwx_text(data), writer)
        del data
    for name, (cmd, _) in programs():
        if name in ("head", "qkv384", "ffn384"):
            summarize("freeane_"+name, bytes(cmd), writer)
    summarize("freeane_chain2", subprocess.check_output([args.linear, "chain", "2"]), writer)


if __name__ == "__main__":
    main()
