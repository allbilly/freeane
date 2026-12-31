#!/usr/bin/env python3
"""Offline H=6, W=144 patch probe for 0x26 (Ph=4) vs 0x36 (Ph=8).

At Pw=64, num_px=3; 0x26 has py=1 on rows 4..5, 0x36 keeps py=0.
Row-major and patch-major host oracles are both provided; the
patch-major oracle is a candidate prediction (H3B), not a spec.
No device access.
"""
import struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from h13_common_decode import make_packet, task_values

H, W, PITCH, DMA, GUARD, CANARY = 6, 144, 288, 320, 4096, 0xa5
STEP = 288

def descriptor(patch, tile_height=None, tile_overlap=0):
    if patch not in (0x26, 0x36):
        raise ValueError("only 0x26 / 0x36 in this probe")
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
          region, PITCH, STEP & 0x1ffff0, 304*H, 304*H,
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

def patch_major_flat_idx(y, x, patch):
    Pw, Ph = {0x26: (64, 4), 0x36: (64, 8)}[patch]
    py, ly = divmod(y, Ph)
    px, lx = divmod(x, Pw)
    ph_eff = min(Ph, H - py * Ph)
    pw_eff = min(Pw, W - px * Pw)
    return py * (Ph * W) + px * (Pw * ph_eff) + ly * pw_eff + lx

def validate_patch_major(data, patch, tile_height=None, tile_overlap=0):
    banks = validate(data, patch, tile_height, tile_overlap)
    dst = bytearray([CANARY]) * (2 * GUARD + H * DMA)
    for y in range(H):
        for x in range(W):
            flat = patch_major_flat_idx(y, x, patch)
            struct.pack_into("<e", dst, GUARD + (flat // W) * DMA + 2 * (flat % W),
                             x + 32 * y + 256 * y + 1 + (x % 17))
    return [banks[0], banks[1], dst]

def run_selftest():
    for th in (3, 6):
        d26, d36 = descriptor(0x26, tile_height=th), descriptor(0x36, tile_height=th)
        assert d26 != d36
        off = task_values(d26, 0)[1][0x2c]
        assert [i for i in range(len(d26)) if d26[i] != d36[i]] == [off]
        b26, b36 = validate(d26, 0x26, th)[2], validate(d36, 0x36, th)[2]
        assert b26 == b36
        for patch, ndiff in ((0x26, 704), (0x36, 720)):
            pm = validate_patch_major(descriptor(patch, tile_height=th), patch, th)[2]
            rm = validate(descriptor(patch, tile_height=th), patch, th)[2]
            diffs = 0
            for y in range(H):
                for x in range(W):
                    if pm[GUARD+y*DMA+2*x:GUARD+y*DMA+2*x+2] != rm[GUARD+y*DMA+2*x:GUARD+y*DMA+2*x+2]:
                        diffs += 1
            assert diffs == ndiff, (patch, diffs, ndiff)
            assert sorted(patch_major_flat_idx(y, x, patch) for y in range(H) for x in range(W)) == list(range(H*W))
    print("SELFTEST PASS: h13_patch_h6_w144.py")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
