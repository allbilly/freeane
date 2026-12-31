"""Decode-only two-channel / two-depth add geometry. No device access.

mode="channel": Cin=Cout=2, channel planes at L2 channel stride.
mode="depth":   Cin=Cout=1, two depth planes via depth strides.
Broadcast flags 8/128 (C) and 4/64 (D) read plane 0 for every output
plane; the oracle predicts exactly that.
"""
import struct

from h13_common_decode import make_packet, task_values

WIDTH = 144
PITCH = WIDTH * 2
DMA = (PITCH + 63) & ~63
GUARD = 4096
CANARY = 0xa5
PLANE_OFF = 512  # channel/depth plane value offset


def descriptor_channel(height, second_step, patch, flag=0, mode="channel", stride_mode="plane"):
    if height not in (2, 4) or second_step not in (288, 304) or patch not in (0x26, 0x36):
        raise ValueError("unsupported geometry")
    if mode not in ("channel", "depth") or flag not in (0, 4, 8, 64, 128):
        raise ValueError("unsupported geometry")
    if stride_mode not in ("plane", "row", "hcw"):
        raise ValueError("unsupported geometry")
    dim = height << 16 | WIDTH
    plane = PITCH * height          # L2 plane bytes (one H x W plane)
    plane_dma = DMA * height       # DMA plane bytes
    # Probe 1A (Gemini advice): size each L2 region by C*D planes of
    # 304*H+64 bytes, so plane 1 does not overlap Src2/Result.
    region = 2 * (304 * height + 64)
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    # Common 0x0004/0x0018 are Din/Dout; 0x000c/0x0010 are Cin/Cout.
    depth = 2 if mode == "depth" else 1
    channels = 2 if mode == "channel" else 1
    common = [dim, depth, 0x2a, channels, channels, dim, depth, 0x5000a021,
              0x2041, 0x10001, height, patch, flag, 0x33, 0, 0]
    # TileDMA: channel index uses PlaneStride, depth index uses
    # DepthStride. Channel mode: PlaneStride = DMA*H, Depth/Group =
    # DMA*H*2. Depth mode: both Plane and Depth strides = DMA*H
    # (the depth flag-0 dump showed DepthStride=2*plane_dma loaded
    # plane 1 from the wrong DMA offset).
    if mode == "depth":
        src = [0x33881, 0x33880, GUARD, DMA, plane_dma, plane_dma, plane_dma,
               GUARD, DMA, plane_dma, plane_dma, plane_dma, 0, 0, 0x1002031, 0x2030, 256] + [0]*11
    else:
        src = [0x33881, 0x33880, GUARD, DMA, plane_dma, 2 * plane_dma, 2 * plane_dma,
               GUARD, DMA, plane_dma, 2 * plane_dma, 2 * plane_dma, 0, 0, 0x1002031, 0x2030, 256] + [0]*11
    # L2 (C-H-W Probe 1A): ChannelStride = plane, RowStride = PITCH /
    # second_step, Depth/Group strides = 2*plane. stride_mode="row" sets
    # the first plane/depth register (0x4814/0x4828) to PITCH instead.
    # stride_mode="hcw" (Probe 1B): ChannelStride = PITCH (one row),
    # RowStride = C*PITCH (all channels of one row); Src2 row stride is
    # C*second_step. Depth/Group strides = 2*plane in both cases.
    if mode == "depth" and stride_mode == "plane":
        # Depth mode L2: plane/depth registers are a whole plane (576),
        # not 2*plane; result strides match.
        l2 = [0, 0x1500172, 0, plane, PITCH, plane, plane,
              region, plane, second_step, plane, plane,
              0x50017a, 2 * region, plane, PITCH, plane, plane]
    elif stride_mode == "hcw":
        l2 = [0, 0x1500172, 0, PITCH, 2 * PITCH, 2 * plane, 2 * plane,
              region, PITCH, 2 * second_step, 2 * plane, 2 * plane,
              0x50017a, 2 * region, PITCH, 2 * PITCH, 2 * plane, 2 * plane]
    else:
        chan = plane
        plane_reg = PITCH if stride_mode == "row" else 2 * plane
        l2 = [0, 0x1500172, 0, chan, PITCH, plane_reg, 2 * plane,
              region, chan, second_step, plane_reg, 2 * plane,
              0x50017a, 2 * region, plane, PITCH, 2 * plane, 2 * plane]
    return (header + make_packet(0x1f800, *([0]*62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, DMA, plane_dma,
                          plane_dma if mode == "depth" else 2 * plane_dma,
                          plane_dma if mode == "depth" else 2 * plane_dma, 0x1002031))


def _value(kind, plane, y, x):
    if kind == 1:
        return x + 32 * y + PLANE_OFF * plane
    return 256 * y + 1 + (x % 17) + PLANE_OFF * plane


def validate_channel(data, mode, flag=0, stride_mode="plane"):
    r, _ = task_values(data, 0)
    h = r[0] >> 16
    if h not in (2, 4) or r[0x30] != flag or r[0x0c] != (2 if mode == "channel" else 1) \
            or r[0x04] != (2 if mode == "depth" else 1) or r[0x18] != (2 if mode == "depth" else 1):
        raise ValueError("inconsistent dimensions")
    plane = PITCH * h
    plane_dma = DMA * h
    # L2 planes must stay inside their regions (Src1 [0, region),
    # Src2 [region, 2*region)), and the result base inside the budget.
    region = 2 * (304 * h + 64)
    if stride_mode == "hcw":
        # Channel-inner: plane 1 is one row (PITCH) in; row step is C*PITCH.
        bounds = ((r[0x4808], 2 * PITCH, 0, region),
                  (r[0x481c], r[0x4824], region, 2 * region))
        plane_off = PITCH
    else:
        bounds = ((r[0x4808], PITCH, 0, region),
                  (r[0x481c], r[0x4824], region, 2 * region))
        plane_off = PITCH * h
    for base, step, low, limit in bounds:
        last = base + plane_off + (h - 1) * step
        if min(base, last) < low or max(base, last) + PITCH > limit:
            raise ValueError("overlapping L2 regions")
    if r[0x4834] + h * PITCH > 16384:
        raise ValueError("L2 budget exceeded")
    planes = 2
    banks = []
    for kind in (1, 2):
        bank = bytearray([CANARY]) * (2 * GUARD + planes * plane_dma)
        for p in range(planes):
            for y in range(h):
                for x in range(WIDTH):
                    offset = GUARD + p * plane_dma + y * DMA + 2 * x
                    struct.pack_into("<e", bank, offset, _value(kind, p, y, x))
                    if struct.unpack_from("<e", bank, offset)[0] != _value(kind, p, y, x):
                        raise ValueError("oracle requires exact FP16 integers")
        pads = [bank[:GUARD], bank[-GUARD:]]
        pads.extend(bank[i + PITCH:i + DMA]
                    for i in range(GUARD, GUARD + planes * plane_dma, DMA))
        if any(byte != CANARY for pad in pads for byte in pad):
            raise ValueError("guard modified")
        banks.append(bank)
    out = bytearray([CANARY]) * (2 * GUARD + planes * plane_dma)
    for p in range(planes):
        for y in range(h):
            for x in range(WIDTH):
                offset = GUARD + p * plane_dma + y * DMA + 2 * x
                # C broadcast (bits 3/7) reads plane 0; D broadcast (bits 2/6)
                # reads plane 0. The other axis is size 1, so its bits are
                # no-ops in this mode.
                if mode == "channel":
                    a_plane = 0 if flag & 8 else p
                    b_plane = 0 if flag & 128 else p
                else:
                    a_plane = 0 if flag & 4 else p
                    b_plane = 0 if flag & 64 else p
                struct.pack_into("<e", out, offset, _value(1, a_plane, y, x) + _value(2, b_plane, y, x))
    banks.append(out)
    return banks


if __name__ == "__main__":
    for mode in ("channel", "depth"):
        for flag in (0, 4, 8, 64, 128):
            data = descriptor_channel(2, 288, 0x26, flag, mode)
            validate_channel(data, mode, flag)
        print(f"{mode} H=2 host guards OK")
