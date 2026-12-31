#!/usr/bin/env python3
"""One guarded H=6, W=144 patch add per invocation. Default: validate only."""
import argparse, fcntl, mmap, os, signal, struct, subprocess, time
from contextlib import ExitStack
from pathlib import Path
from h13_patch_h6_w144 import descriptor, validate, validate_patch_major, H, W, PITCH, DMA, GUARD, CANARY
from h13_common_decode import task_values

ROOT = Path(__file__).resolve().parents[1]
SIZE = 16384
BO = struct.Struct("<IIQQ")
SUBMIT = struct.Struct("<Q36I")

def prepare(data, patch, tile_height=None, tile_overlap=0, oracle="row_major"):
    if data != descriptor(patch, tile_height=tile_height, tile_overlap=tile_overlap):
        raise ValueError("unexpected descriptor")
    regs, _ = task_values(data, 0)
    for base in (0x13808, 0x1381c, 0x17804):
        start, row, plane, depth, group = (regs[base + i*4] for i in range(5))
        if (start < GUARD or row != DMA or plane != depth or plane != H*DMA
                or group or start + H*DMA > SIZE - GUARD
                or any(x % 64 for x in (start, row, plane))):
            raise ValueError("DMA out of bounds")
    banks = (validate_patch_major if oracle == "patch_major" else validate)(
        data, patch, tile_height, tile_overlap)
    for bank in banks:
        bank.extend(bytes([CANARY]) * (SIZE - len(bank)))
    return banks

def check(banks, actual):
    if len(actual) != 3 or any(len(b) != SIZE for b in actual):
        raise ValueError("invalid mapping size")
    if any(actual[i][:] != banks[i] for i in (0, 1)):
        raise ValueError("source or source guard changed")
    out = actual[2][:]
    bad = 0
    for y in range(H):
        start = GUARD + y*DMA
        for i in range(start, start + PITCH, 2):
            bad += out[i:i+2] != banks[2][i:i+2]
    end = GUARD + H*DMA
    if out[:GUARD] != banks[2][:GUARD] or out[end:] != banks[2][end:]:
        raise ValueError("output guard changed")
    print(f"output: {bad} bad of {H*W}, inputs and outer guards intact", flush=True)
    if bad:
        raise ValueError("incorrect FP16 output")

def submit(data, banks, dump=None):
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
        handles = [cmd, 0, 0, 0, dst, a, b] + [0]*25
        req = bytearray(SUBMIT.pack(len(data), 1, len(data), *handles, cmd, 0))
        signal.alarm(5)
        try:
            start = time.monotonic_ns()
            fcntl.ioctl(fd, 0xc0986443, req)
            print(f"submit: {(time.monotonic_ns()-start)/1e6:.3f} ms", flush=True)
        finally:
            signal.alarm(0)
        if dump:
            with open(dump, "wb") as f:
                f.write(result[:])
            print(f"dumped {SIZE} bytes to {dump}", flush=True)
        check(banks, (src_a, src_b, result))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--patch", type=lambda s: int(s, 0), choices=(0x26, 0x36), required=True)
    p.add_argument("--tile-height", type=int, default=None)
    p.add_argument("--tile-overlap", type=int, default=0)
    p.add_argument("--oracle", choices=("row_major", "patch_major"), default="row_major")
    p.add_argument("--dump", default=None)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    command = descriptor(args.patch, tile_height=args.tile_height, tile_overlap=args.tile_overlap)
    expected = prepare(command, args.patch, args.tile_height, args.tile_overlap, args.oracle)
    print(f"validated {len(command)} bytes H={H} W={W} patch={args.patch:#x} tile_height={args.tile_height or H} tile_overlap={args.tile_overlap} oracle={args.oracle}", flush=True)
    if args.submit:
        submit(command, expected, args.dump)
