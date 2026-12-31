#!/usr/bin/env python3
"""Unique-ID coordinate probe for transpose bits 8/9/10 (0x0030).

Standard non-transposed DMA layout (asahi_elementwise descriptor),
baseline-gated single ioctl. Host inputs: Src1 = 0.0 everywhere;
Src2[c, y, x] = 1 + x + 160*y + 512*c (exact FP16 integers).
A dump then directly reveals the hardware address map
src_coord(c, y, x) via v = int(out) - 1; src_c, rem = divmod(v, 512);
src_y, src_x = divmod(rem, 160).
Default: validate in memory only.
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

from asahi_elementwise import CANARY, DMA, GUARD, PITCH, WIDTH, descriptor
from asahi_add_probe import BO, ROOT, SIZE, SUBMIT


def unique_bank(height):
    """Src2 unique-ID bank: value 1 + x + 160*y (+ 512*c, c=0 here)."""
    bank = bytearray([CANARY]) * (2 * GUARD + height * DMA)
    for y in range(height):
        for x in range(WIDTH):
            struct.pack_into("<e", bank, GUARD + y * DMA + 2 * x, 1 + x + 160 * y)
    return bank


def zero_bank(height):
    bank = bytearray([CANARY]) * (2 * GUARD + height * DMA)
    for y in range(height):
        for x in range(WIDTH):
            struct.pack_into("<e", bank, GUARD + y * DMA + 2 * x, 0.0)
    return bank


def prepare(data, height, step, patch, flag, unique_src="src2"):
    if data != descriptor(height, step, patch, flag):
        raise ValueError("unexpected descriptor")
    if unique_src == "src2":
        banks = [zero_bank(height), unique_bank(height), bytearray([CANARY]) * SIZE]
    elif unique_src == "src1":
        banks = [unique_bank(height), zero_bank(height), bytearray([CANARY]) * SIZE]
    else:
        raise ValueError("unique_src must be src1 or src2")

    for bank in banks:
        bank.extend(bytes([CANARY]) * (SIZE - len(bank)))
    return banks


def decode_dump(dump, height):
    """Print (c, y, x) -> (src_c, src_y, src_x) for first 16 per row."""
    for y in range(height):
        row = []
        for x in range(16):
            v_raw = struct.unpack_from("<e", dump, GUARD + y * DMA + 2 * x)[0]
            v = int(v_raw) - 1
            if v < 0 or v_raw != int(v_raw):
                row.append((x, "raw", hex(struct.unpack_from("<H", dump, GUARD + y * DMA + 2 * x)[0])))
            else:
                src_c, rem = divmod(v, 512)
                src_y, src_x = divmod(rem, 160)
                row.append((x, (src_c, src_y, src_x)))
        print(f"  row {y}: {row}")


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
            decode_dump(result[:], height)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--height", type=int, choices=(2, 4), required=True)
    p.add_argument("--step", type=int, choices=(-288, 288, 304), default=288)
    p.add_argument("--patch", type=lambda s: int(s, 0), choices=(0x26, 0x36), default=0x26)
    p.add_argument("--flag", type=int, choices=(256, 512, 1024), required=True)
    p.add_argument("--unique-src", choices=("src1", "src2"), default="src2")
    p.add_argument("--dump", default=None)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    command = descriptor(args.height, args.step, args.patch, args.flag)
    expected = prepare(command, args.height, args.step, args.patch, args.flag,
                       unique_src=args.unique_src)
    print(f"validated {len(command)} bytes H={args.height} step={args.step} patch={args.patch:#x} flag={args.flag:#x} unique-ID {args.unique_src}", flush=True)
    if args.submit:
        submit(command, expected, args.height, args.dump)
