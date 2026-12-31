"""Offline rounding and fixed-producer stride discriminators. No device I/O."""
import struct

from asahi_elementwise import DMA, GUARD, PITCH, WIDTH, descriptor, validate
from h13_common_decode import decode_l2_4824


def half(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def rounding():
    # Original H=8 data. In [2048,4096) the binary16 spacing is two.
    misses = {name: [] for name in ("nearest_even", "toward_zero", "upward", "ties_odd")}
    for y in range(8):
        for x in range(WIDTH):
            a, b = x+32*y, 256*y+1+x%17
            if half(a) != a or half(b) != b:
                raise ValueError("inexact input")
            n = a+b
            lo = n if n < 2048 else n & ~1
            hi = 2*n-lo
            even, odd = (lo, hi) if lo % 4 == 0 else (hi, lo)
            for name, prediction in zip(misses, (even, lo, hi, odd)):
                if prediction != half(n):
                    misses[name].append((y, x))
    return misses


def bounded_max():
    peak = 0
    for h in (2, 4, 8):
        for step in (-288, 288, 304):
            for patch in (0x26, 0x36):
                banks = validate(descriptor(h, step, patch))
                for y in range(h):
                    for x in range(WIDTH):
                        pos = GUARD + DMA*y + 2*x
                        a, b, c = (struct.unpack_from("<e", bank, pos)[0] for bank in banks)
                        if not (0 <= a <= c <= 2048 and 0 <= b <= c and a+b == c):
                            raise ValueError("non-exact sum")
                        peak = max(peak, int(c))
    return peak


def stride_outputs(height):
    """Fixed ascending producer, centered consumer. Only the read step varies."""
    if height not in (2, 4):
        raise ValueError("unsupported height")
    rows = 2*height-1
    # Row tags distinguish both directions and a repeated center row.
    memory = bytearray(rows*PITCH)
    for row in range(rows):
        for x in range(WIDTH):
            struct.pack_into("<e", memory, row*PITCH+2*x, 128*row+1+x%17)
    base = (height-1)*PITCH
    outputs = {}
    for word in (0x1ffee0, 0, 0x120):
        step = decode_l2_4824({0x4824: word})["stride_bytes"]
        result = []
        for y in range(height):
            start = base+y*step
            if start < 0 or start+PITCH > len(memory):
                raise ValueError("consumer outside producer region")
            for x in range(WIDTH):
                b = struct.unpack_from("<e", memory, start+2*x)[0]
                result.append(x+32*y+b)
        outputs[word] = struct.pack(f"<{len(result)}e", *result)
    return outputs


if __name__ == "__main__":
    print("Original H=8 mismatches vs nearest-even:", {k: len(v) for k,v in rounding().items()})
    print("18 bounded configurations, maximum sum:", bounded_max())
    for height in (2, 4):
        for word, output in stride_outputs(height).items():
            print(f"H={height} 0x4824={word:#x} first column:",
                  [int(struct.unpack_from("<e", output, y*PITCH)[0]) for y in range(height)])
