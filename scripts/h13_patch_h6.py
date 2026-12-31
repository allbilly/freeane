#!/usr/bin/env python3
"""Offline H=6, W=64 patch probe for 0x26 (Ph=4) vs 0x36 (Ph=8).

0x26 exercises py=1 on rows 4..5; 0x36 keeps all rows at py=0.
Predictions: rows 0..3 match the row-major oracle under both;
rows 4..5 are exact if TileDmaDst handles multi-py, else an offset
jump reveals S_py. No device access.
"""
import struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from h13_common_decode import make_packet, task_values

H, W, PITCH, DMA, GUARD, CANARY = 6, 64, 128, 192, 4096, 0xa5

def descriptor(patch, step=288, tile_height=None, tile_overlap=0):
    if patch not in (0x26, 0x36, 0x44):
        raise ValueError("only 0x26 / 0x36 / 0x44 in this probe")
    if tile_height is None:
        tile_height = H
    if not (1 <= tile_height <= H and 0 <= tile_overlap < tile_height):
        raise ValueError("unsupported tile geometry")
    dim = H << 16 | W
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    common = [dim, 1, 0x2a, 1, 1, dim, 1, 0x5000a021, 0x2041, 0x10001,
              tile_height | (tile_overlap << 16), patch, 0, 0x33, 0, 0]
    span = DMA * H
    region = 304 * H + 64
    src = [0x33881, 0x33880, GUARD, DMA, span, span, 0,
           GUARD, DMA, span, span, 0, 0, 0, 0x1002031, 0x2030, 256] + [0]*11
    l2 = [0, 0x1500172, 0, PITCH, PITCH, PITCH*H, PITCH*H,
          region, PITCH, step & 0x1ffff0, 304*H, 304*H,
          0x50017a, 2*region, 0, 0, 0, 0]
    return (header + make_packet(0x1f800, *([0]*62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, DMA, span, span, 0, 0x1002031))

def validate(data, patch, tile_height=None, tile_overlap=0):
    if tile_height is None:
        tile_height = H
    r, _ = task_values(data, 0)
    assert (r[0] >> 16, r[0] & 0xffff, r[0x28], r[0x2c]) == (H, W, tile_height | (tile_overlap << 16), patch)
    assert r[0x480c] == PITCH and r[0x4834] + H*PITCH <= 16384
    banks = [bytearray([CANARY]) * (2*GUARD + H*DMA) for _ in range(3)]
    for y in range(H):
        for x in range(W):
            a, b = x + 32*y, 256*y + 1 + (x % 17)
            for bank, v in zip(banks, (a, b, a + b)):
                struct.pack_into("<e", bank, GUARD + y*DMA + 2*x, v)
    return banks

def run_selftest():
    d26, d36 = descriptor(0x26), descriptor(0x36)
    assert d26 != d36
    off = task_values(d26, 0)[1][0x2c]
    assert [i for i in range(len(d26)) if d26[i] != d36[i]] == [off]
    b26, b36 = validate(d26, 0x26)[2], validate(d36, 0x36)[2]
    assert b26 == b36  # oracle identical; only py handling can differ
    for y in range(4):  # py=0 rows identical under both patches
        assert b26[GUARD+y*DMA:GUARD+y*DMA+PITCH] == b36[GUARD+y*DMA:GUARD+y*DMA+PITCH]
    print("SELFTEST PASS: h13_patch_h6.py")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
