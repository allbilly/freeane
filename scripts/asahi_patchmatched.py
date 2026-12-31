#!/usr/bin/env python3
"""Decode-only patch-matched output DMA geometry. No ioctl/device access.

Patch 0x02 (Pw=4, Ph=1) hardware evidence: DMA row y held the first
4 elements of global row y-1 at columns 140-143, then zeros — the
output L2 plane is laid patch-by-patch with a row stride 4 elements
short of a full row (140 elements = 280 bytes), not 144.
A patch-matched output DMA descriptor therefore sets the output
DMA RowStride/PlaneStride to 280 bytes (140 elements) instead of
the normal 288-byte DMA pitch, so the DMA dump reads the L2 plane
in the same patch-major order the hardware wrote it.
"""
import struct

from h13_common_decode import make_packet, task_values

WIDTH = 144
PITCH = WIDTH * 2
DMA = (PITCH + 63) & ~63
PATCH_STRIDE = 280  # 140 elements: patch-major L2 row stride for 0x02
GUARD = 4096
SIZE = 16384
CANARY = 0xa5


def descriptor_patchmatched(height, second_step=288, patch=0x02):
    if height not in (2, 4) or second_step not in (-288, 288, 304) or patch != 0x02:
        raise ValueError("patch-matched descriptor is only for patch 0x02, H=2/H=4")
    dim = height << 16 | WIDTH
    span = DMA * height
    region = 304 * height + 64
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    common = [dim, 1, 0x2a, 1, 1, dim, 1, 0x5000a021, 0x2041,
              0x10001, height, patch, 0, 0x33, 0, 0]
    src = [0x33881, 0x33880, GUARD, DMA, span, span, 0,
           GUARD, DMA, span, span, 0, 0, 0, 0x1002031, 0x2030, 256] + [0] * 11
    second_base = region + max(0, -second_step) * (height - 1)
    l2 = [0, 0x1500172, 0, PITCH, PITCH, PITCH * height, PITCH * height,
          second_base, PITCH, second_step & 0x1ffff0, 304 * height, 304 * height,
          0x50017a, 2 * region, 0, 0, 0, 0]
    # Patch-matched output DMA: RowStride/PlaneStride/DepthStride = 280.
    out_span = PATCH_STRIDE * height
    return (header + make_packet(0x1f800, *([0] * 62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, PATCH_STRIDE, out_span, out_span, 0, 0x1002031))


def validate_patchmatched(data, height):
    r, _ = task_values(data, 0)
    assert r[0] == height << 16 | WIDTH and r[0x2c] == 0x02
    assert (r[0x17804], r[0x17808], r[0x1780c], r[0x17810]) == (
        GUARD, PATCH_STRIDE, PATCH_STRIDE * height, PATCH_STRIDE * height), "output DMA not patch-matched"
    banks = [bytearray([CANARY]) * (2 * GUARD + height * DMA) for _ in range(3)]
    for bank, addr in zip(banks, (0x13808, 0x1381c, 0x17804)):
        if (r[addr], r[addr + 4], r[addr + 8]) != (GUARD, DMA, height * DMA) and addr != 0x17804:
            raise ValueError("unsafe DMA geometry")
    for y in range(height):
        for x in range(WIDTH):
            offset = GUARD + y * DMA + 2 * x
            a, b = x + 32 * y, 256 * y + 1 + (x % 17)
            for bank, value in zip(banks, (a, b, a + b)):
                struct.pack_into("<e", bank, offset, value)
                if struct.unpack_from("<e", bank, offset)[0] != value:
                    raise ValueError("oracle requires exact FP16 integers")
    # Output bank is read patch-major: element (y, x) at GUARD + y*280 + 2*x.
    out = bytearray([CANARY]) * SIZE
    for y in range(height):
        for x in range(WIDTH):
            struct.pack_into("<e", out, GUARD + y * PATCH_STRIDE + 2 * x,
                             (x + 32 * y) + (256 * y + 1 + (x % 17)))
    return banks, out


if __name__ == "__main__":
    for h in (2, 4):
        data = descriptor_patchmatched(h)
        banks, out = validate_patchmatched(data, h)
        print(f"patch-matched 0x02 H={h} host guards OK, {len(data)} bytes")
