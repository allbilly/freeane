"""Guarded positive-only exact-dot comparison. Dry-run unless explicitly enabled."""
import argparse
from contextlib import ExitStack
import fcntl
import mmap
import os
import signal
import struct
import subprocess

from asahi_add_probe import BO, ROOT, SIZE, SUBMIT
from asahi_fixed_stride import ROW, ROWS, WIDTH, compare_pair, guarded_pair, require, broadcast_pair


def baseline():
    log = subprocess.check_output(["build/chain_probe", "1", "--submit"], cwd=ROOT,
                                  timeout=10, text=True)
    print(log, end="", flush=True)
    return log.rstrip().endswith("output: 0 bad of 18432")


def run(program, broadcast=False):
    pair = broadcast_pair(program, broadcast) if broadcast else guarded_pair(program)
    require(os.environ.get("FREEANE_CHAIN_SUBMIT_CONFIRM") == "1" and
            mmap.PAGESIZE == SIZE, "confirmation and 16 KiB pages required")
    subprocess.run(["bash", "scripts/check-ane-driver.sh"], cwd=ROOT, check=True)
    allowed = iter(data for data, _ in pair.values())
    inputs = b"".join(struct.pack("<576e", *([1.5]*(8*r)+[1.]*(WIDTH-8*r)))
                      for r in range(ROWS))
    weights = struct.pack("<e", 0.5) * (WIDTH*WIDTH)

    def capture(data):
        require(data == next(allowed), "unexpected command or order")
        with ExitStack() as stack:
            fd = os.open("/dev/accel/accel0", os.O_RDWR)
            stack.callback(os.close, fd)
            readonly = []

            def alloc(payload, immutable=True):
                size = (len(payload)+SIZE-1) // SIZE * SIZE
                req = bytearray(BO.pack(0, 0, size, 0))
                fcntl.ioctl(fd, 0xc0186441, req)
                handle, _, actual, offset = BO.unpack(req)
                require(handle and actual == size, "unexpected allocation")
                buf = stack.enter_context(mmap.mmap(fd, size, offset=offset))
                initial = payload.ljust(size, b"\0")
                buf[:] = initial
                if immutable:
                    readonly.append((buf, initial))
                return handle, buf

            boot = bytearray(data[:504])
            boot[2] = 0x40
            cmd, _ = alloc(data)
            bootstrap, _ = alloc(bytes(boot))
            constant, _ = alloc(bytes(SIZE))
            scratch, work = alloc(bytes(4096*ROWS*2) + b"\xa5"*SIZE, False)
            x, _ = alloc(inputs)
            w, _ = alloc(weights)
            bias, _ = alloc(bytes(ROW))
            count = ROW*ROWS
            dst, out = alloc(b"\x7e"*count + b"\xa5"*4096, False)
            handles = [cmd, 0, constant, scratch, x, w, bias, dst] + [0]*24
            request = bytearray(SUBMIT.pack(len(data), 4, 504, *handles, bootstrap, 0))
            signal.alarm(5)
            try:
                fcntl.ioctl(fd, 0xc0986443, request)
            finally:
                signal.alarm(0)
            intact = (all(buf[:] == initial for buf, initial in readonly)
                      and work[-SIZE:] == b"\xa5"*SIZE
                      and out[count:] == (b"\xa5"*4096).ljust(len(out)-count, b"\0"))
            return out[:count], intact

    return compare_pair(program, baseline, capture, broadcast)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--broadcast", type=int, choices=(2, 32), nargs="?", const=32)
    args = parser.parse_args()
    original = subprocess.check_output([ROOT / ".ci/asahi-offline/test-h13g-linear", "exact-dot"])
    if args.submit:
        print(run(original, args.broadcast))
    else:
        pair = broadcast_pair(original, args.broadcast) if args.broadcast else guarded_pair(original)
        print("Dry run: validated cases", list(pair), "no device opened")
