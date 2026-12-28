"""Create ports and a tensor index over an existing F16 GGML model. No HWX or MIL."""
import argparse
from pathlib import Path
import math
import struct

import numpy as np


def prepare(model, out):
    size = model.stat().st_size
    tensors = {}
    with model.open("rb") as f:
        def ints(n):
            return struct.unpack("<" + "i"*n, f.read(4*n))

        magic, vocab, ctx, d, heads, layers, _, _, _, _, mels, fmt = ints(12)
        if ((magic, ctx, mels, fmt) != (0x67676d6c, 1500, 80, 1) or
                (d, heads, layers) not in ((384, 6, 4), (512, 8, 6), (768, 12, 12))):
            raise ValueError("expected F16 Whisper tiny, base or small")
        if ints(2) != (80, 201):
            raise ValueError("unexpected filter dimensions")
        f.seek(80*201*4, 1)
        count, = ints(1)
        if not 0 < count <= vocab <= 65536:
            raise ValueError("invalid vocabulary")
        for _ in range(count):
            n, = ints(1)
            if n < 0:
                raise ValueError("invalid vocabulary entry")
            f.seek(n, 1)
        while f.tell() < size:
            rank, n, kind = ints(3)
            if not 1 <= rank <= 4 or not 0 < n < 1024 or kind not in (0, 1):
                raise ValueError("unsupported tensor")
            shape = ints(rank)
            name = f.read(n).decode()
            length = math.prod(shape)
            end = f.tell() + length * (2 if kind else 4)
            if min(shape) <= 0 or end > size:
                raise ValueError("invalid tensor extent")
            if name.startswith("encoder."):
                if name in tensors:
                    raise ValueError("duplicate encoder tensor")
                tensors[name] = (f.tell(), length, kind)
            f.seek(end)
        offset, count, kind = tensors["encoder.positional_embedding"]
        if count != 1500*d or len(tensors) != 7+15*layers:
            raise ValueError("incomplete encoder")
        f.seek(offset)
        pos = np.fromfile(f, "<f2" if kind else "<f4", count=count)
    out.mkdir(parents=True, exist_ok=False)
    (out/"model.bin").symlink_to(model.resolve())
    pos.reshape(1500, d).T.astype("<f2").tofile(out/"pos.f16")
    (out/"ports.txt").write_text(f"mel 240000\npos {count}\noutput {count}\n")
    with (out/"encoder.idx").open("w") as index:
        print("FREEANE_V1", d, layers, size, file=index)
        for name, fields in tensors.items():
            print(name[8:], *fields, file=index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.model, args.out)
