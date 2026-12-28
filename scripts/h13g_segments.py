"""Build fixed-shape register programs from geometry only, never from a dump."""
import sys
from pathlib import Path

import numpy as np

from scripts import h13g_ffn as proj, h13g_head


def programs():
    for d in (384, 512):
        weight = np.zeros((d, d), dtype="<f2")
        bias = np.zeros(d, dtype="<f2")
        pair = weight, bias
        yield f"qkv{d}", proj.projections(d, None, [pair, (weight, None), pair])
        up = np.zeros((4*d, d), dtype="<f2")
        yield f"ffn{d}", proj.generate(up, np.zeros(4*d), up.T, np.zeros(33))
    yield "head", h13g_head.generate()


def header(path, custom=None):
    x = np.arange(-16, 17)/4
    knots = .5*x*(1+np.tanh(np.sqrt(2/np.pi)*x*(1+.044715*x*x)))
    if custom:
        knots = np.load(custom, allow_pickle=False)
    with path.open("w") as out:
        def emit(name, data):
            print(f"constexpr unsigned char {name}[] = {{", file=out)
            for i in range(0, len(data), 32):
                print(",".join(map(str, data[i:i+32]))+",", file=out)
            print("};", file=out)
        emit("gelu", proj.table(knots))
        for name, (cmd, data) in programs():
            emit(name, cmd)
            print(f"constexpr size_t {name}_bytes = {len(data)};", file=out)
            if name == "head":
                emit("softmax", data)


if __name__ == "__main__":
    header(Path(sys.argv[1]), *sys.argv[2:])
