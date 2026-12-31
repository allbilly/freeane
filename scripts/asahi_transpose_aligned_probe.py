#!/usr/bin/env python3
"""One guarded 16-byte-aligned transposed-source add per invocation.

Default: validate in memory only. --submit requires
FREEANE_CHAIN_SUBMIT_CONFIRM=1, driver check, baseline gate
`output: 0 bad of 18432`, and performs a single ioctl (5 s alarm).
"""
import argparse
import fcntl
import mmap
import os
from pathlib import Path
import signal
import struct
import subprocess
import time
from contextlib import ExitStack

from asahi_transpose_aligned import (
    CANARY, DMA, GUARD, WIDTH,
    descriptor_transpose_aligned, validate_transpose_aligned,
)
from asahi_add_probe import BO, ROOT, SIZE, SUBMIT


def prepare(data, height, second_step, patch, transpose):
    if data != descriptor_transpose_aligned(height, second_step, patch, transpose):
        raise ValueError("unexpected descriptor")
    banks = validate_transpose_aligned(data, transpose)
    for bank in banks:
        bank.extend(bytes([CANARY]) * (SIZE - len(bank)))
    return banks


def check(banks, actual, height):
    if any(len(bank) != SIZE for bank in actual) or len(actual) != 3:
        raise ValueError("invalid mapping size")
    if any(actual[i][:] != banks[i] for i in (0, 1)):
        raise ValueError("source or source guard changed")
    out = actual[2][:]
    bad = 0
    for y in range(height):
        start = GUARD + y * DMA
        for i in range(start, start + WIDTH * 2, 2):
            bad += out[i:i + 2] != banks[2][i:i + 2]
    end = GUARD + height * DMA
    if out[:GUARD] != banks[2][:GUARD] or out[end:] != banks[2][end:]:
        raise ValueError("output guard changed")
    print(f"output: {bad} bad of {height * WIDTH}, inputs and outer guards intact")
    if bad:
        raise ValueError("incorrect FP16 output")


def submit(data, banks, height, dump=None):
    if height not in (2, 4):
        raise SystemExit("H=8 is offline only")
    if os.getenv("FREEANE_CHAIN_SUBMIT_CONFIRM") != "1" or mmap.PAGESIZE != SIZE:
        raise SystemExit("requires explicit confirmation and 16 KiB pages")
    subprocess.run(["bash", "scripts/check-ane-driver.sh"], cwd=ROOT, check=True)
    gate = subprocess.check_output(["build/chain_probe", "1", "--submit"],
                                   cwd=ROOT, text=True, timeout=10)
    print(gate, end="", flush=True)
    if not gate.rstrip().endswith("output: 0 bad of 18432"):
        raise SystemExit("baseline failed")
    with ExitStack() as stack:
        fd = os.open("/dev/accel/accel0", os.O_RDWR)
        stack.callback(os.close, fd)

        def allocate(initial):
            req = bytearray(BO.pack(0, 0, SIZE, 0))
            fcntl.ioctl(fd, 0xc0186441, req)
            handle, _, size, offset = BO.unpack(req)
            if not handle or size != SIZE:
                raise ValueError("unexpected BO")
            buf = stack.enter_context(mmap.mmap(fd, SIZE, offset=offset))
            buf[:] = initial
            return handle, buf

        cmd, _ = allocate(data.ljust(SIZE, b"\0"))
        a, src_a = allocate(banks[0])
        b, src_b = allocate(banks[1])
        dst, result = allocate(bytes([CANARY]) * SIZE)
        handles = [cmd, 0, 0, 0, dst, a, b] + [0] * 25
        req = bytearray(SUBMIT.pack(len(data), 1, len(data), *handles, cmd, 0))
        signal.alarm(5)
        try:
            start = time.monotonic_ns()
            fcntl.ioctl(fd, 0xc0986443, req)
            print(f"submit: {(time.monotonic_ns() - start) / 1e6:.3f} ms")
        finally:
            signal.alarm(0)
        if dump:
            with open(dump, "wb") as f:
                f.write(result[:])
            print(f"dumped {SIZE} bytes to {dump}", flush=True)
        check(banks, (src_a, src_b, result), height)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--height", type=int, choices=(2, 4), required=True)
    p.add_argument("--step", type=int, choices=(288, 304), required=True)
    p.add_argument("--patch", type=lambda s: int(s, 0), choices=(0x26, 0x36), required=True)
    p.add_argument("--transpose", type=int, choices=(1, 2), required=True)
    p.add_argument("--dump", default=None)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    config = (args.height, args.step, args.patch, args.transpose)
    command = descriptor_transpose_aligned(*config)
    expected = prepare(command, *config)
    print(f"validated {len(command)} bytes H={args.height} step={args.step} patch={args.patch:#x} aligned transpose Src{args.transpose}", flush=True)
    if args.submit:
        submit(command, expected, args.height, args.dump)
