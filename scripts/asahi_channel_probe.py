"""One guarded multi-plane add per invocation. Default: validate in memory only."""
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

from asahi_channel import CANARY, DMA, GUARD, PITCH, descriptor_channel, validate_channel
from h13_common_decode import task_values

ROOT = Path(__file__).resolve().parents[1]
SIZE = 16384
BO = struct.Struct("<IIQQ")
SUBMIT = struct.Struct("<Q36I")


def prepare(data, height, second_step, patch, flag=0, mode="channel", stride_mode="plane"):
    if data != descriptor_channel(height, second_step, patch, flag, mode, stride_mode):
        raise ValueError("unexpected descriptor")
    regs, _ = task_values(data, 0)
    plane_dma = DMA * height
    want_depth = plane_dma if mode == "depth" else 2 * plane_dma
    for base in (0x13808, 0x1381c, 0x17804):
        start, row, plane, depth, group = (regs[base + i * 4] for i in range(5))
        end = start + 2 * plane_dma + (height - 1) * DMA + PITCH
        if (start < GUARD or row != DMA or plane != plane_dma or depth != want_depth
                or group != want_depth or end > SIZE - GUARD
                or any(x % 64 for x in (start, row, plane, depth, group))):
            raise ValueError("DMA out of bounds")
    banks = validate_channel(data, mode, flag, stride_mode)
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
    for p in range(2):
        for y in range(height):
            start = GUARD + p * DMA * height + y * DMA
            for i in range(start, start + PITCH, 2):
                bad += out[i:i + 2] != banks[2][i:i + 2]
    end = GUARD + 2 * DMA * height
    if out[:GUARD] != banks[2][:GUARD] or out[end:] != banks[2][end:]:
        raise ValueError("output guard changed")
    print(f"output: {bad} bad of {2 * height * PITCH // 2}, inputs and outer guards intact")
    if bad:
        raise ValueError("incorrect FP16 output")


def submit(data, banks, height, dump=None):
    if height not in (2, 4):
        raise SystemExit("H=8 is offline only after an incorrect result")
    if os.getenv("FREEANE_CHAIN_SUBMIT_CONFIRM") != "1" or mmap.PAGESIZE != SIZE:
        raise SystemExit("requires explicit confirmation and 16 KiB pages")
    subprocess.run(["bash", "scripts/check-ane-driver.sh"], cwd=ROOT, check=True)
    gate = subprocess.check_output(["build/chain_probe", "1", "--submit"], cwd=ROOT,
                                   text=True, timeout=10)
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

        cmd, _ = allocate(data.ljust(SIZE, b'\0'))
        a, src_a = allocate(banks[0])
        b, src_b = allocate(banks[1])
        dst, result = allocate(bytes([CANARY]) * SIZE)
        handles = [cmd, 0, 0, 0, dst, a, b] + [0] * 25
        req = bytearray(SUBMIT.pack(len(data), 1, len(data), *handles, cmd, 0))
        # A single ioctl. Never retry or continue on a fault.
        signal.alarm(5)
        try:
            start = time.monotonic_ns()
            fcntl.ioctl(fd, 0xc0986443, req)
            print(f"submit: {(time.monotonic_ns() - start) / 1e6:.3f} ms")
        finally:
            signal.alarm(0)
        if dump:
            # Preserve the raw output even when the oracle check below fails.
            with open(dump, "wb") as f:
                f.write(result[:])
            print(f"dumped {SIZE} bytes to {dump}", flush=True)
        check(banks, (src_a, src_b, result), height)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--height", type=int, choices=(2, 4), required=True)
    p.add_argument("--step", type=int, choices=(288, 304), required=True)
    p.add_argument("--patch", type=lambda s: int(s, 0), choices=(0x26, 0x36), required=True)
    p.add_argument("--flag", type=int, choices=(0, 4, 8, 64, 128), default=0)
    p.add_argument("--mode", choices=("channel", "depth"), required=True)
    p.add_argument("--stride-mode", choices=("plane", "row", "hcw"), default="plane")
    p.add_argument("--dump", default=None)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    config = (args.height, args.step, args.patch, args.flag, args.mode, args.stride_mode)
    command = descriptor_channel(*config)
    expected = prepare(command, *config)
    print(f"validated {len(command)} bytes H={args.height} step={args.step} "
          f"patch={args.patch:#x} flag={args.flag:#x} mode={args.mode} stride_mode={args.stride_mode}", flush=True)
    if args.submit:
        submit(command, expected, args.height, args.dump)
