#!/usr/bin/env python3
"""Decode-only 16-byte-aligned transposed-source add geometry.

No ioctl or device access. Same transposed DMA plane as
asahi_transpose (W rows of H elements at a 64-byte DMA pitch,
element (y, x) at GUARD + x*DMA_T + 2*y), but the L2 x-stride is
16 bytes (aligned) instead of H*2 (8 bytes at H=4, unaligned),
and the L2 y-stride is 2 bytes (element size). Previous
transposed-descriptor attempts wedged on hardware; the M6 study
transferable invariant is 16-byte L2 alignment, so this variant
tests whether alignment alone fixes the DMA->L2 layout.
"""
import struct

from h13_common_decode import make_packet, task_values

WIDTH = 144
PITCH = WIDTH * 2
DMA = (PITCH + 63) & ~63
DMA_T = 64
GUARD = 4096
SIZE = 16384
CANARY = 0xa5
PITCH_T = 16  # aligned L2 x-stride (bytes)


def descriptor_transpose_aligned(height, second_step, patch, transpose):
    """transpose: 1 = first source, 2 = second source."""
    if height not in (2, 4) or second_step not in (288, 304) or patch not in (0x26, 0x36) or transpose not in (1, 2):
        raise ValueError("unsupported geometry")
    dim = height << 16 | WIDTH
    span = DMA * height
    span_t = DMA_T * WIDTH
    region = 304 * height + 64
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    flag = 256 if transpose == 1 else 512
    common = [dim, 1, 0x2a, 1, 1, dim, 1, 0x5000a021, 0x2041,
              0x10001, height, patch, flag, 0x33, 0, 0]

    def src_for(t):
        return ([0x33881, 0x33880, GUARD, DMA_T, span_t, span_t, 0] if t
                else [0x33881, 0x33880, GUARD, DMA, span, span, 0])

    src = src_for(transpose == 1) + src_for(transpose == 2) + [0, 0, 0, 0x1002031, 0x2030, 256] + [0] * 11
    second_base = region
    l2 = [0, 0x1500172, 0, PITCH_T if transpose == 1 else PITCH,
          2 if transpose == 1 else PITCH,
          PITCH_T * WIDTH if transpose == 1 else PITCH * height,
          PITCH_T * WIDTH if transpose == 1 else PITCH * height,
          second_base, PITCH_T if transpose == 2 else PITCH,
          2 if transpose == 2 else second_step,
          PITCH_T * WIDTH if transpose == 2 else 304 * height,
          PITCH_T * WIDTH if transpose == 2 else 304 * height,
          0x50017a, 2 * region, 0, 0, 0, 0]
    return (header + make_packet(0x1f800, *([0] * 62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, DMA, span, span, 0, 0x1002031))


def validate_transpose_aligned(data, transpose):
    r, _ = task_values(data, 0)
    h = r[0] >> 16
    if h not in (2, 4) or r[0x30] != (256 if transpose == 1 else 512):
        raise ValueError("inconsistent dimensions")
    # Aligned L2 strides: transposed source ChannelStride 16, RowStride 2.
    if transpose == 1:
        assert (r[0x480c], r[0x4810], r[0x4814], r[0x4818]) == (PITCH_T, 2, PITCH_T * WIDTH, PITCH_T * WIDTH)
    if transpose == 2:
        assert (r[0x4820], r[0x4824], r[0x4828], r[0x482c]) == (PITCH_T, 2, PITCH_T * WIDTH, PITCH_T * WIDTH)
    banks = []
    for t in (1, 2):
        rows = WIDTH if t == transpose else h
        row_bytes = DMA_T if t == transpose else DMA
        bank = bytearray([CANARY]) * SIZE
        for y in range(h):
            for x in range(WIDTH):
                if t == transpose:
                    offset = GUARD + x * DMA_T + 2 * y
                    value = x + 32 * y if t == 1 else 256 * y + 1 + (x % 17)
                else:
                    offset = GUARD + y * DMA + 2 * x
                    value = x + 32 * y if t == 1 else 256 * y + 1 + (x % 17)
                struct.pack_into("<e", bank, offset, value)
                if struct.unpack_from("<e", bank, offset)[0] != value:
                    raise ValueError("oracle requires exact FP16 integers")
        pads = [bank[:GUARD], bank[GUARD + rows * row_bytes:]]
        # DMA-plane pitch is H*2 bytes per x-row (L2 x-stride 16 is separate).
        pitch = h * 2 if t == transpose else PITCH
        pads.extend(bank[i + pitch:i + row_bytes]
                    for i in range(GUARD, GUARD + rows * row_bytes, row_bytes))
        if any(byte != CANARY for pad in pads for byte in pad):
            raise ValueError("guard modified")
        banks.append(bank)
    out = bytearray([CANARY]) * SIZE
    for y in range(h):
        for x in range(WIDTH):
            offset = GUARD + y * DMA + 2 * x
            struct.pack_into("<e", out, offset, (x + 32 * y) + (256 * y + 1 + (x % 17)))
    banks.append(out)
    return banks


if __name__ == "__main__":
    for transpose in (1, 2):
        data = descriptor_transpose_aligned(4, 288, 0x26, transpose)
        validate_transpose_aligned(data, transpose)
        print(f"aligned transposed Src{transpose} H=4 host guards OK, {len(data)} bytes")
