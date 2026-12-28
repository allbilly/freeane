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


def fitted_knots():
    # Fit the interpolant over the entire domain, independent of audio/model.
    grid = np.arange(-16, 17)/4
    x = np.linspace(-4, 4, 65537)
    basis = np.stack([np.interp(x, grid, r) for r in np.eye(33)], axis=1)
    y = .5*x*(1+np.tanh(np.sqrt(2/np.pi)*x*(1+.044715*x*x)))
    return np.linalg.lstsq(basis, y, rcond=None)[0].astype("<f2")


def header(path, custom=None):
    knots = fitted_knots()
    if custom:
        knots = np.load(custom, allow_pickle=False)
    with path.open("w") as out:
        def emit(name, data):
            print(f"constexpr unsigned char {name}[] = {{", file=out)
            for i in range(0, len(data), 32):
                print(",".join(map(str, data[i:i+32]))+",", file=out)
            print("};", file=out)
        print(f"constexpr bool default_knots = {'false' if custom else 'true'};", file=out)
        emit("gelu", proj.table(knots))
        for name, (cmd, data) in programs():
            emit(name, cmd)
            print(f"constexpr size_t {name}_bytes = {len(data)};", file=out)
            if name == "head":
                emit("softmax", data)


if __name__ == "__main__":
    header(Path(sys.argv[1]), *sys.argv[2:])
