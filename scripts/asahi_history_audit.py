"""Inspect reachable compiler blobs without checking out or executing them."""
import csv
import re
import subprocess
import sys
import zlib

from h13_common_decode import hwx_text, task_values, u32


def inspect(data):
    if data.startswith(b"\xce\xfa\xef\xbe"):
        data = hwx_text(data)
    pos = count = stride = 0
    matches = []
    while True:
        regs, _ = task_values(data, pos)
        count += 1
        if regs.get(0x480c) == 288:
            stride += 1
            h = (regs[0] >> 16) & 0x7fff
            if h in (2, 4):
                matches.append(f"{pos:#x}:H{h}:W{regs[0]&0x7fff}:{regs[0x4824]:#x}")
        end = u32(data, pos+28)
        if not end:
            return count, stride, ";".join(matches)
        if not pos+40 <= end <= len(data)-40:
            raise ValueError("invalid task link")
        pos = end


if __name__ == "__main__":
    git = ["git", "-C", sys.argv[1]]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["blob", "path", "tasks", "stride288", "matches", "error"])
    for line in subprocess.check_output(git+["rev-list", "--objects", "--all"], text=True).splitlines():
        oid, _, path = line.partition(" ")
        if not re.search(r"(?:\.hwx|/commands\.bin|/(?:commands|model\.hwx)(?:\.template)?\.zlib)$", path):
            continue
        data = subprocess.check_output(git+["cat-file", "blob", oid])
        try:
            if path.endswith(".zlib"):
                data = zlib.decompress(data)
            writer.writerow([oid, path, *inspect(data), ""])
        except (ValueError, zlib.error, KeyError) as exc:
            writer.writerow([oid, path, "", "", "", str(exc)])
