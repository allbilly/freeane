#!/usr/bin/env python3
"""Offline 16-byte-aligned transpose layout (0x0030 bits 8/9, candidate-only).

Square H=W=16: row stride 32 B, plane 512 B, so normal and transposed
row/channel strides are both 16-byte aligned (HAL GetL2Alignment).
Rejects flag 1 (bit 0), H=8 add, patch 0x02, and unaligned strides.
No device access; hardware use requires the baseline gate first.
"""
import struct, sys
from dataclasses import dataclass
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from h13_common_decode import make_packet, task_values

L2_ALIGN, MIN_ROW, GUARD, CANARY = 16, 8, 4096, 0xa5

@dataclass
class TransposeLayout:
    H: int; W: int; flag: int; row_stride: int; plane_bytes: int
    src1_base: int; src2_base: int; dst_base: int; region: int

def build_layout(H=16, W=16, flag=0):
    if flag == 1:
        raise ValueError("BLOCKED: bit 0 (flag=1) is do-not-retry")
    if flag not in (0, 256, 512):
        raise ValueError("only control / bit 8 / bit 9 in this probe")
    if H == 8 or W == 8:
        raise ValueError("BLOCKED: H=8 add is offline only (do-not-retry)")
    if H < MIN_ROW or W < MIN_ROW or (H*2) % L2_ALIGN or (W*2) % L2_ALIGN:
        raise ValueError("BLOCKED (unaligned): H and W must give >=16 B strides")
    if H != W:
        raise ValueError("initial isolation requires square H==W")
    row, plane = W*2, W*2*H
    region = plane + 64
    return TransposeLayout(H, W, flag, row, plane, 0, region, 2*region, region)

def descriptor(layout):
    """Descriptor mirroring asahi_elementwise with W=H=16, patch 0x26."""
    H, W = layout.H, layout.W
    pitch, dma = W*2, (W*2 + 63) & ~63
    dim = H << 16 | W
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    common = [dim, 1, 0x2a, 1, 1, dim, 1, 0x5000a021, 0x2041, 0x10001,
              H, 0x26, layout.flag, 0x33, 0, 0]
    src = [0x33881, 0x33880, GUARD, dma, dma*H, dma*H, 0,
            GUARD, dma, dma*H, dma*H, 0, 0, 0, 0x1002031, 0x2030, 256] + [0]*11
    l2 = [0, 0x1500172, 0, pitch, pitch, pitch*H, pitch*H,
          layout.region, pitch, 288, 304*H, 304*H,
          0x50017a, 2*layout.region, 0, 0, 0, 0]
    return (header + make_packet(0x1f800, *([0]*62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, dma, dma*H, dma*H, 0, 0x1002031))

def predict(layout, transposed):
    """Host oracle. Transposed read swaps (y,x) of the source plane."""
    H, W = layout.H, layout.W
    dma = (W*2 + 63) & ~63
    out = bytearray([CANARY]) * (2*GUARD + H*dma)
    for y in range(H):
        for x in range(W):
            sy, sx = (x, y) if transposed else (y, x)
            a, b = sx + 32*sy, 256*sy + 1 + (sx % 17)
            struct.pack_into("<e", out, GUARD + y*dma + 2*x, a + b)
    return out

def run_selftest():
    for flag in (0, 256, 512):
        lay = build_layout(16, 16, flag)
        assert lay.row_stride == 32 and lay.plane_bytes == 512
        assert lay.src2_base - lay.src1_base == lay.region
        regs, _ = task_values(descriptor(lay), 0)
        assert regs[0x30] == flag and regs[0x28] == 16
    assert predict(build_layout(16, 16, 0), False) != predict(build_layout(16, 16, 0), True)
    for bad in ((16, 16, 1), (8, 8, 0), (16, 8, 0)):
        try:
            build_layout(*bad); raise AssertionError(bad)
        except ValueError:
            pass
    print("SELFTEST PASS: h13_transpose_probe.py")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
