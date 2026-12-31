#!/usr/bin/env python3
"""One guarded PadBottom probe per invocation. Default: validate only.

PadBottom=1 encodes Common 0x0028 high bits (H16 candidate field)
as tile_height | (pad_bottom << 26). Prediction: zero_bottom_tail —
last pad_bottom rows zero, other rows oracle-exact. PadTop=1
faulted ENOSPC previously; PadBottom is tried first.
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

from h13_common_decode import make_packet, task_values
from asahi_add_probe import BO, ROOT, SIZE, SUBMIT
from asahi_elementwise import CANARY, DMA, GUARD, PITCH, WIDTH

PAD_BOTTOM = 1


def descriptor_padbottom(height, second_step=288, patch=0x26):
    if height not in (2, 4) or second_step not in (-288, 288, 304) or patch not in (0x26, 0x36):
        raise ValueError("unsupported geometry")
    dim = height << 16 | WIDTH
    span = DMA * height
    region = 304 * height + 64
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    common = [dim, 1, 0x2a, 1, 1, dim, 1, 0x5000a021, 0x2041,
              0x10001, height | (PAD_BOTTOM << 26), patch, 0, 0x33, 0, 0]
    src = [0x33881, 0x33880, GUARD, DMA, span, span, 0,
           GUARD, DMA, span, span, 0, 0, 0, 0x1002031, 0x2030, 256] + [0] * 11
    second_base = region + max(0, -second_step) * (height - 1)
    l2 = [0, 0x1500172, 0, PITCH, PITCH, PITCH * height, PITCH * height,
          second_base, PITCH, second_step & 0x1ffff0, 304 * height, 304 * height,
          0x50017a, 2 * region, 0, 0, 0, 0]
    return (header + make_packet(0x1f800, *([0] * 62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, DMA, span, span, 0, 0x1002031))


def validate_padbottom(data, height):
    r, _ = task_values(data, 0)
    assert r[0] == height << 16 | WIDTH
    assert r[0x28] == height | (PAD_BOTTOM << 26), "pad_bottom not encoded"
    banks = [bytearray([CANARY]) * (2 * GUARD + height * DMA) for _ in range(3)]
    for y in range(height):
        for x in range(WIDTH):
            offset = GUARD + y * DMA + 2 * x
            a, b = x + 32 * y, 256 * y + 1 + (x % 17)
            expected = 0.0 if y >= height - PAD_BOTTOM else a + b
            for bank, value in zip(banks, (a, b, expected)):
                struct.pack_into("<e", bank, offset, value)
    return banks


def prepare(data, height, step):
    if data != descriptor_padbottom(height, step):
        raise ValueError("unexpected descriptor")
    banks = validate_padbottom(data, height)
    for bank in banks:
        bank.extend(bytes([CANARY]) * (SIZE - len(bank)))
    return banks


def check(banks, actual, height):
    if any(actual[i][:] != banks[i] for i in (0, 1)):
        raise ValueError("source or source guard changed")
    out = actual[2][:]
    bad = sum(1 for y in range(height) for i in range(GUARD + y * DMA, GUARD + y * DMA + PITCH, 2)
               if out[i:i + 2] != banks[2][i:i + 2])
    print(f"output: {bad} bad of {height * PITCH // 2}, inputs and outer guards intact")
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
    p.add_argument("--step", type=int, choices=(-288, 288, 304), default=288)
    p.add_argument("--patch", type=lambda s: int(s, 0), choices=(0x26, 0x36), default=0x26)
    p.add_argument("--dump", default=None)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    command = descriptor_padbottom(args.height, args.step, args.patch)
    expected = prepare(command, args.height, args.step)
    print(f"validated {len(command)} bytes H={args.height} step={args.step} patch={args.patch:#x} pad_bottom=1", flush=True)
    if args.submit:
        submit(command, expected, args.height, args.dump)
