"""Decode-only two-source add geometry. No ioctl or device access."""
import struct

from asahi_pe_audit import cross_swap
from h13_common_decode import make_packet, task_values

WIDTH = 144
PITCH = WIDTH * 2
DMA = (PITCH + 63) & ~63
GUARD = 4096
CANARY = 0xa5


def descriptor(height, second_step, patch, flag=0, tile_height=None, tile_overlap=0):
    """Synthetic, single-channel FP16 layout. Steps are in bytes."""
    if height not in (2, 4, 8) or second_step not in (-288, 288, 304) or patch not in (0x02, 0x16, 0x26, 0x36, 0x44, 0x09, 0x15, 0x14, 0x45) or flag not in (0, 1, 4, 8, 16, 64, 128, 256, 512, 1024):
        raise ValueError("unsupported geometry")
    if tile_height is None:
        tile_height = height
    if not (1 <= tile_height <= height and 0 <= tile_overlap < tile_height):
        raise ValueError("unsupported tile geometry")
    dim = height << 16 | WIDTH
    span = DMA * height
    # Reserve room for either row spacing, including after a cross-swap.
    region = 304 * height + 64
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    common = [dim, 1, 0x2a, 1, 1, dim, 1, 0x5000a021, 0x2041,
              0x10001, tile_height | (tile_overlap << 16), patch, flag, 0x33, 0, 0]
    src = [0x33881, 0x33880, GUARD, DMA, span, span, 0,
           GUARD, DMA, span, span, 0, 0, 0, 0x1002031, 0x2030, 256] + [0]*11
    second_base = region + max(0, -second_step)*(height-1)
    l2 = [0, 0x1500172, 0, PITCH, PITCH, PITCH*height, PITCH*height,
          second_base, PITCH, second_step & 0x1ffff0, 304*height, 304*height,
          0x50017a, 2*region, 0, 0, 0, 0]
    return (header + make_packet(0x1f800, *([0]*62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, DMA, span, span, 0, 0x1002031))


def validate(data, flag=0, tile_height=None, tile_overlap=0):
    r, _ = task_values(data, 0)
    h = r[0] >> 16
    if tile_height is None:
        tile_height = h
    if h not in (2, 4, 8) or r[0] != h << 16 | WIDTH or r[0x14] != r[0] or r[0x28] != tile_height | (tile_overlap << 16) or r[0x30] != flag:
        raise ValueError("inconsistent dimensions")
    if r[0x480c] != PITCH or r[0x4824] not in (288, 304, (-288 & 0x1ffff0)):
        raise ValueError("unexpected L2 stride")
    second = (r[0x4824] ^ 0x100000) - 0x100000
    region = 304*h+64
    for base, step, low, limit in ((r[0x4808], r[0x4810], 0, region),
                                   (r[0x481c], second, region, r[0x4834])):
        last = base + (h-1)*step
        if abs(step) < PITCH or min(base,last) < low or max(base,last)+PITCH > limit:
            raise ValueError("overlapping L2 regions")
    if r[0x4834] + h*PITCH > 16384:
        raise ValueError("L2 budget exceeded")
    # Host oracle: verify both red zones and the unused end of every DMA row.
    banks = [bytearray([CANARY])*(2*GUARD+h*DMA) for _ in range(3)]
    for bank, addr in zip(banks, (0x13808, 0x1381c, 0x17804)):
        if (r[addr], r[addr+4], r[addr+8]) != (GUARD, DMA, h*DMA):
            raise ValueError("unsafe DMA geometry")
    for y in range(h):
        for x in range(WIDTH):
            offset = GUARD+y*DMA+2*x
            a, b = x+32*y, (128 if h == 8 else 256)*y+1+(x % 17)
            # Width broadcast reads the x=0 element for every x; sources
            # themselves stay fully loaded, only the expected sum changes.
            # Hardware (H=4 dump): flag 16 broadcasts the first source's W
            # (reads x=0), flag 1 is the second source's W broadcast.
            expected = ((32*y if flag & 16 else a)
                        + ((128 if h == 8 else 256)*y+1 if flag & 1 else b))
            for bank, value in zip(banks, (a, b, expected)):
                struct.pack_into("<e", bank, offset, value)
                if struct.unpack_from("<e", bank, offset)[0] != value:
                    raise ValueError("oracle requires exact FP16 integers")
    for bank in banks:
        pads = [bank[:GUARD], bank[-GUARD:]]
        pads.extend(bank[i+PITCH:i+DMA] for i in range(GUARD, GUARD+h*DMA, DMA))
        if any(byte != CANARY for pad in pads for byte in pad):
            raise ValueError("guard modified")
    return banks


if __name__ == "__main__":
    for patch in (0x26, 0x36):
        a, b = descriptor(2, 288, patch), descriptor(4, 304, patch)
        for label, data in zip("ABCD", [a, b] + cross_swap(a, b)):
            validate(data)
            regs, _ = task_values(data, 0)
            print(f"synthetic {label} H={regs[0x28]} pitch={regs[0x480c]} "
                  f"second={regs[0x4824]} patch={patch:#x} host guards OK")
